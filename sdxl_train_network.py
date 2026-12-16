# Modified in this fork to support deterministic training and read-only latent caches.
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Union

import torch
from accelerate import Accelerator
from library.device_utils import init_ipex, clean_memory_on_device

init_ipex()

from library import sdxl_model_util, sdxl_train_util, strategy_base, strategy_sd, strategy_sdxl
import library.args as args_util
import library.model_io as model_io
from library.dataset import DatasetGroup, MinimalDataset
import train_network
from library import determinism
from library.noise_variation import NoiseVariation
from library.utils import setup_logging

setup_logging()
import logging

logger = logging.getLogger(__name__)


class PreparedLatentsStrategy(strategy_sd.SdSdxlLatentsCachingStrategy):
    """Reject cache misses before VAE sampling can advance the training RNG."""

    def cache_batch_latents(self, vae, image_infos, flip_aug, alpha_mask, random_crop):
        raise RuntimeError(
            f"Missing or invalid prepared SDXL latent for {image_infos[0].absolute_path}. "
            "Prepare the complete cache with python -m tools.cache_latents --sdxl before training."
        )


class SdxlNetworkTrainer(train_network.NetworkTrainer):
    def __init__(self):
        super().__init__()
        self.vae_scale_factor = sdxl_model_util.VAE_SCALE_FACTOR
        self.is_sdxl = True
        self._pending_hash = None

    def train(self, args):
        self.noise_variation = NoiseVariation.from_args(args)
        path = args.pretrained_model_name_or_path
        if args.debug_dataset or not path or not os.path.isfile(path):
            return super().train(args)

        # Overlap the full metadata hash with loading the model and preparing the dataset.
        # Keep the result local to this training so a later run always reads its own file.
        with ThreadPoolExecutor(max_workers=1) as worker:
            self._pending_hash = (os.stat(path), worker.submit(model_io.calculate_sha256, path))
            try:
                return super().train(args)
            finally:
                self._pending_hash = None

    def checkpoint_sha256(self, path):
        if self._pending_hash is not None:
            original, pending = self._pending_hash
            digest = pending.result()
            current = os.stat(path)
            if (
                os.path.samestat(original, current)
                and original.st_size == current.st_size
                and original.st_mtime_ns == current.st_mtime_ns
            ):
                return digest
        return super().checkpoint_sha256(path)

    def assert_extra_args(
        self,
        args,
        train_dataset_group: Union[DatasetGroup, MinimalDataset],
        val_dataset_group: Optional[DatasetGroup],
    ):
        sdxl_train_util.verify_sdxl_training_args(args)

        if args.cache_text_encoder_outputs:
            assert (
                train_dataset_group.is_text_encoder_output_cacheable()
            ), "when caching Text Encoder output, either caption_dropout_rate, shuffle_caption, token_warmup_step or caption_tag_dropout_rate cannot be used / Text Encoderの出力をキャッシュするときはcaption_dropout_rate, shuffle_caption, token_warmup_step, caption_tag_dropout_rateは使えません"

        assert (
            args.network_train_unet_only or not args.cache_text_encoder_outputs
        ), "network for Text Encoder cannot be trained with caching Text Encoder outputs / Text Encoderの出力をキャッシュしながらText Encoderのネットワークを学習することはできません"

        train_dataset_group.verify_bucket_reso_steps(32)
        if val_dataset_group is not None:
            val_dataset_group.verify_bucket_reso_steps(32)

    def load_target_model(self, args, weight_dtype, accelerator):
        (
            load_stable_diffusion_format,
            text_encoder1,
            text_encoder2,
            vae,
            unet,
            logit_scale,
            ckpt_info,
        ) = sdxl_train_util.load_target_model(args, accelerator, sdxl_model_util.MODEL_VERSION_SDXL_BASE_V1_0, weight_dtype)

        self.load_stable_diffusion_format = load_stable_diffusion_format
        self.logit_scale = logit_scale
        self.ckpt_info = ckpt_info

        # モデルに xformers とか memory efficient attention を組み込む
        model_io.replace_unet_modules(unet, args.mem_eff_attn, args.xformers, args.sdpa)
        if torch.__version__ >= "2.0.0":  # PyTorch 2.0.0 以上対応のxformersなら以下が使える
            vae.set_use_memory_efficient_attention_xformers(args.xformers)

        return sdxl_model_util.MODEL_VERSION_SDXL_BASE_V1_0, [text_encoder1, text_encoder2], vae, unet

    def prepare_text_encoder_grad_ckpt_workaround(self, index, text_encoder):
        # Transformers can already propagate gradients through the embedding output.
        # In that case the frozen CLIP tables need no gradient buffers of their own.
        if getattr(text_encoder, "_require_grads_hook", None) is None:
            super().prepare_text_encoder_grad_ckpt_workaround(index, text_encoder)

    def get_tokenize_strategy(self, args):
        return strategy_sdxl.SdxlTokenizeStrategy(args.max_token_length, args.tokenizer_cache_dir)

    def get_tokenizers(self, tokenize_strategy: strategy_sdxl.SdxlTokenizeStrategy):
        return [tokenize_strategy.tokenizer1, tokenize_strategy.tokenizer2]

    def get_latents_caching_strategy(self, args):
        strict_disk = getattr(args, "force_deterministic", False) and args.cache_latents_to_disk
        if strict_disk or getattr(args, "require_cached_latents", False):
            if not args.cache_latents_to_disk or args.skip_cache_check:
                raise ValueError("--require_cached_latents requires disk caching with cache checks enabled.")
            return PreparedLatentsStrategy(False, True, args.vae_batch_size, False)
        return strategy_sd.SdSdxlLatentsCachingStrategy(
            False, args.cache_latents_to_disk, args.vae_batch_size, args.skip_cache_check
        )

    def get_text_encoding_strategy(self, args):
        return strategy_sdxl.SdxlTextEncodingStrategy()

    def get_models_for_text_encoding(self, args, accelerator, text_encoders):
        return text_encoders + [accelerator.unwrap_model(text_encoders[-1])]

    def get_text_encoder_outputs_caching_strategy(self, args):
        if args.cache_text_encoder_outputs:
            return strategy_sdxl.SdxlTextEncoderOutputsCachingStrategy(
                args.cache_text_encoder_outputs_to_disk, None, args.skip_cache_check, is_weighted=args.weighted_captions
            )
        else:
            return None

    def cache_text_encoder_outputs_if_needed(
        self, args, accelerator: Accelerator, unet, vae, text_encoders, dataset: DatasetGroup, weight_dtype
    ):
        if args.cache_text_encoder_outputs:
            if not args.lowram:
                # メモリ消費を減らす
                logger.info("move vae and unet to cpu to save memory")
                org_vae_device = vae.device
                org_unet_device = unet.device
                vae.to("cpu")
                unet.to("cpu")
                clean_memory_on_device(accelerator.device)

            # When TE is not be trained, it will not be prepared so we need to use explicit autocast
            text_encoders[0].to(accelerator.device, dtype=weight_dtype)
            text_encoders[1].to(accelerator.device, dtype=weight_dtype)
            with accelerator.autocast():
                dataset.new_cache_text_encoder_outputs(text_encoders + [accelerator.unwrap_model(text_encoders[-1])], accelerator)
            accelerator.wait_for_everyone()

            text_encoders[0].to("cpu", dtype=torch.float32)  # Text Encoder doesn't work with fp16 on CPU
            text_encoders[1].to("cpu", dtype=torch.float32)
            clean_memory_on_device(accelerator.device)

            if not args.lowram:
                logger.info("move vae and unet back to original device")
                vae.to(org_vae_device)
                unet.to(org_unet_device)
        else:
            # Text Encoderから毎回出力を取得するので、GPUに乗せておく
            text_encoders[0].to(accelerator.device, dtype=weight_dtype)
            text_encoders[1].to(accelerator.device, dtype=weight_dtype)

    def call_unet(
        self,
        args,
        accelerator,
        unet,
        noisy_latents,
        timesteps,
        text_conds,
        batch,
        weight_dtype,
        indices: Optional[List[int]] = None,
    ):
        noisy_latents = noisy_latents.to(weight_dtype)  # TODO check why noisy_latents is not weight_dtype

        # get size embeddings
        orig_size = batch["original_sizes_hw"]
        crop_size = batch["crop_top_lefts"]
        target_size = batch["target_sizes_hw"]
        embs = sdxl_train_util.get_size_embeddings(orig_size, crop_size, target_size, accelerator.device).to(weight_dtype)

        # concat embeddings
        encoder_hidden_states1, encoder_hidden_states2, pool2 = text_conds
        vector_embedding = torch.cat([pool2, embs], dim=1).to(weight_dtype)
        text_embedding = torch.cat([encoder_hidden_states1, encoder_hidden_states2], dim=2).to(weight_dtype)

        if indices is not None and len(indices) > 0:
            noisy_latents = noisy_latents[indices]
            timesteps = timesteps[indices]
            text_embedding = text_embedding[indices]
            vector_embedding = vector_embedding[indices]

        noise_pred = unet(noisy_latents, timesteps, text_embedding, vector_embedding)
        return noise_pred

    def sample_images(self, accelerator, args, epoch, global_step, device, vae, tokenizer, text_encoder, unet):
        sdxl_train_util.sample_images(accelerator, args, epoch, global_step, device, vae, tokenizer, text_encoder, unet)


def setup_parser() -> argparse.ArgumentParser:
    parser = train_network.setup_parser()
    sdxl_train_util.add_sdxl_training_arguments(parser)
    determinism.add_determinism_argument(parser)
    parser.add_argument(
        "--require_cached_latents", action="store_true", help="Fail on missing or invalid SDXL disk latents."
    )
    parser.add_argument("--variation_seed", type=int, default=0, help="Unsigned 64-bit seed for an independent noise stream.")
    parser.add_argument(
        "--variation_strength", type=float, default=0.0, help="Mix independent noise into the training draw (0 to 1)."
    )
    return parser


if __name__ == "__main__":
    parser = setup_parser()

    args = parser.parse_args()
    args_util.verify_command_line_training_args(args)
    args = args_util.read_config_from_file(args, parser)

    determinism.configure_determinism(args)
    trainer = SdxlNetworkTrainer()
    trainer.train(args)

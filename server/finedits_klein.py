# FINEdits (finedits.py) on FLUX.2 [klein] base 4B instead of SD3 Medium: same algorithm,
# with the klein pipeline's prompt encoding, VAE, token packing and schedule.
import numpy as np
import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
import torch.nn.functional as F
from copy import deepcopy
import gc
from torchvision.transforms.functional import gaussian_blur
from progress import ptqdm
from device import DEVICE, DTYPE, empty_cache

# Full fine-tuning with 8-bit Adam holds the 3.9B weights, their grads and the optimizer
# state: ~22 GB before activations. Smaller GPUs train a LoRA adapter instead.
FULL_FINETUNE_MIN_VRAM = 40e9
LORA_RANK = 32
LORA_LR = 1e-4
# Every linear projection of the 5 double-stream and 20 single-stream blocks (attention and MLP).
LORA_TARGETS = (
    r".*\.attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out|to_qkv_mlp_proj)"
    r"|single_transformer_blocks\.\d+\.attn\.to_out"
    r"|.*\.(ff|ff_context)\.(linear_in|linear_out)"
)
# Chat-template tokens ("<|im_start|>user\n") ahead of the prompt's own in the text embeddings.
PROMPT_OFFSET = 3

def logit_sampler(mean_logit : float = 0, std_logit : float = 1, batch_size : int = 10, device : str = DEVICE, dtype = DTYPE):
    u = torch.normal(mean=mean_logit, std=std_logit, size=(batch_size,), device=device, dtype = dtype)
    u = torch.nn.functional.sigmoid(u)
    return u

def kmeans_mask(map_tensor):
    from sklearn.cluster import KMeans
    km = KMeans(2, n_init=1, random_state=42).fit(map_tensor.cpu().numpy().reshape(-1,1))
    mask = torch.from_numpy(km.labels_.reshape(map_tensor.shape)).float()
    return mask if km.cluster_centers_[0] < km.cluster_centers_[1] else 1-mask

class FINEditsKlein:
    def __init__(self,pipe):
        self.pipe = pipe
        self.transformer_copy = deepcopy(pipe.transformer).to("cpu")
        self.attn = {}

    def _get_indexes(self,prompt,concept):
        def find_indexes(prompt_token_list,indexes,concept):
            concept = concept.replace(" ","").replace(",","")
            word = "" 
            for i in indexes:
                word += prompt_token_list[i]
            word = word.replace(" ","").replace(",","")
            if  word == concept:
                return indexes
            elif word in concept:
                indexes.append(indexes[-1]+1)
                return find_indexes(prompt_token_list,indexes,concept)
            elif word not in concept and prompt_token_list[indexes[-1]] not in concept:
                indexes = [indexes[-1]+1]
                return find_indexes(prompt_token_list,indexes,concept)
            elif word not in concept and prompt_token_list[indexes[-1]] in concept:
                indexes = [indexes[-1]]
            return find_indexes(prompt_token_list,indexes,concept)

        tokens = self.pipe.tokenizer.encode(prompt)
        prompt_token_list = [self.pipe.tokenizer.decode([token]) for token in tokens]

        idxs = find_indexes(prompt_token_list,[0],concept.replace(" ","").replace(",","").replace(".",""))
        
        return idxs

    @torch.no_grad()
    def _prepare_z0(self,img):
        # Kept as the pipeline's 4D latents (patchified, batch-normed: B, 128, H/16, W/16) so the
        # loops below stay FINEdits'; they are packed into tokens only for the transformer.
        self.pipe.vae.to(DEVICE)
        img = self.pipe.image_processor.preprocess(img, height=img.height, width=img.width)
        image = img.to(device=DEVICE, dtype = DTYPE)
        init_latents = self.pipe._encode_vae_image(image, generator=None)
        z0 = torch.cat([init_latents], dim=0)
        self.latent_ids = self.pipe._prepare_latent_ids(z0).to(DEVICE)
        self.pipe.vae.cpu()
        return z0

    @torch.no_grad()
    def _prepare_prompt_embeds(self,prompt,neg_prompt=""):
        # klein has no pooled embedding; the text position ids take its place in the pair.
        self.pipe.text_encoder.to(DEVICE)
        prompt_embeds, text_ids = self.pipe.encode_prompt(prompt=prompt, device=DEVICE)
        negative_prompt_embeds, _ = self.pipe.encode_prompt(prompt=neg_prompt, device=DEVICE)

        prompt_embeds = torch.cat([negative_prompt_embeds,prompt_embeds],dim=0)

        self.pipe.text_encoder.cpu()

        return prompt_embeds,text_ids

    def _transformer(self,hidden_states,timestep,encoder_hidden_states,txt_ids):
        """klein's transformer on FINEdits' 4D latents: packed into tokens, timestep in [0, 1]."""
        b, c, h, w = hidden_states.shape
        out = self.pipe.transformer(
            hidden_states = self.pipe._pack_latents(hidden_states),
            timestep = timestep / 1000,
            guidance = None,
            encoder_hidden_states = encoder_hidden_states,
            txt_ids = txt_ids,
            img_ids = self.latent_ids,
            return_dict = False,
        )[0]
        return out.permute(0, 2, 1).reshape(b, c, h, w)

    def _plug_attn_map_hook(self,block_idx):
        def get_attn_maps_hook(model,args,kwargs,output):
            hidden_states = kwargs["hidden_states"]
            encoder_hidden_states = kwargs["encoder_hidden_states"]

            batch_size = hidden_states.shape[0]

            # `sample` projections.
            query = model.to_q(hidden_states)
            key = model.to_k(hidden_states)
            value = model.to_v(hidden_states)

            inner_dim = key.shape[-1]
            head_dim = inner_dim // model.heads
            query = query.view(batch_size, -1, model.heads, head_dim).transpose(1, 2)
            key = key.view(batch_size, -1, model.heads, head_dim).transpose(1, 2)
            value = value.view(batch_size, -1, model.heads, head_dim).transpose(1, 2)

            if model.norm_q is not None:
                query = model.norm_q(query)
            if model.norm_k is not None:
                key = model.norm_k(key)

            # `context` projections.
            if encoder_hidden_states is not None:
                encoder_hidden_states_query_proj = model.add_q_proj(encoder_hidden_states)
                encoder_hidden_states_key_proj = model.add_k_proj(encoder_hidden_states)
                encoder_hidden_states_value_proj = model.add_v_proj(encoder_hidden_states)

                encoder_hidden_states_query_proj = encoder_hidden_states_query_proj.view(
                    batch_size, -1, model.heads, head_dim
                ).transpose(1, 2)
                encoder_hidden_states_key_proj = encoder_hidden_states_key_proj.view(
                    batch_size, -1, model.heads, head_dim
                ).transpose(1, 2)
                encoder_hidden_states_value_proj = encoder_hidden_states_value_proj.view(
                    batch_size, -1, model.heads, head_dim
                ).transpose(1, 2)

                if model.norm_added_q is not None:
                    encoder_hidden_states_query_proj = model.norm_added_q(encoder_hidden_states_query_proj)
                if model.norm_added_k is not None:
                    encoder_hidden_states_key_proj = model.norm_added_k(encoder_hidden_states_key_proj)

                query = torch.cat([query, encoder_hidden_states_query_proj], dim=2)
                key = torch.cat([key, encoder_hidden_states_key_proj], dim=2)
                value = torch.cat([value, encoder_hidden_states_value_proj], dim=2)

            dtype = query.dtype
            attention_scores = head_dim ** -0.5 * (query @ key.transpose(-1, -2))
            attention_probs = attention_scores.softmax(dim=-1)
            del attention_scores
            attention_probs = attention_probs[1].to(dtype)
            self.attn["attn"] = attention_probs

        _ = self.pipe.transformer.transformer_blocks[block_idx].attn.register_forward_hook(get_attn_maps_hook,with_kwargs=True)

    def _remove_hooks(self):
        for block in self.pipe.transformer.transformer_blocks:
            if hasattr(block.attn, '_forward_hooks'):
                block.attn._forward_hooks.clear()
            if hasattr(block.attn, '_forward_hooks_with_kwargs'):
                block.attn._forward_hooks_with_kwargs.clear()

    def _compute_mask(
            self,
            latent,
            t,
            prompt_embeds,
            text_ids,
            indexes,
            kernel_size,
            do_gaussian_blur
        ):
        model_input = torch.cat([latent]*2)
        timestep = t.expand(model_input.shape[0])
        _ = self._transformer(
            hidden_states = model_input,
            timestep = timestep,
            encoder_hidden_states = prompt_embeds,
            txt_ids = text_ids
        )
        attn = self.attn["attn"]
        self._remove_hooks()
        # One token per latent position here (SD3: 2x2 patches), so the map is already latent-sized.
        h, w = latent.shape[-2:]
        if len(indexes) == 1:
            start = indexes[0] + h*w + PROMPT_OFFSET
            map = attn[:,:h*w,start].mean(0).reshape(h,w).float()
        else:
            start = indexes[0] + h*w + PROMPT_OFFSET
            end = indexes[-1] + h*w + PROMPT_OFFSET
            map = attn[:,:h*w,start:end+1].mean([0,-1]).squeeze().reshape(h,w).float()
        mask = kmeans_mask(map)
        mask = F.max_pool2d(mask.unsqueeze(0).unsqueeze(0),kernel_size=kernel_size, stride=1, padding=kernel_size//2).squeeze()
        if do_gaussian_blur:
            mask = gaussian_blur(mask.unsqueeze(0).unsqueeze(0),kernel_size=9,sigma=9).squeeze() #ajouté
        return mask
    
    @torch.no_grad()
    def ft_invert(
        self,
        img,
        prompt,
        num_train_steps = 100,
        simulated_batch_size = 10,
        batch_size = 1,
        num_inversion_steps = 50,
        fine_tune = True,
        lr = 5e-5,
        cfg = 4,
        mask = None
    ):
        # The previous image's inversion is void from here on, also if this run is cut short.
        self.__dict__.pop("zts_ref", None)
        # Latent-sized, 1 where edit() may change the image; None for everywhere.
        self.mask = mask
        prompt_embeds,text_ids = self._prepare_prompt_embeds(
            prompt
        )
        self.z0 = self._prepare_z0(img)

        if fine_tune:
            self._reset_transformer()
            # Activations of 25 blocks over ~4.6k tokens don't fit next to the weights otherwise.
            self.pipe.transformer.enable_gradient_checkpointing()
            if DEVICE == "cuda" and torch.cuda.get_device_properties(0).total_memory >= FULL_FINETUNE_MIN_VRAM:
                import bitsandbytes as bnb  # CUDA-only; plain Adam elsewhere
                self.pipe.transformer.requires_grad_(True)
                optimizer = bnb.optim.Adam8bit(self.pipe.transformer.parameters(),lr=lr)
            else:
                # Full fine-tuning doesn't fit (MPS's unified memory, GPUs under 40 GB): train a
                # LoRA adapter on every projection of both block kinds instead.
                from peft import LoraConfig
                self.pipe.transformer.requires_grad_(False)
                self.pipe.transformer.add_adapter(LoraConfig(
                    r=LORA_RANK,
                    lora_alpha=LORA_RANK,
                    target_modules=LORA_TARGETS,
                ))
                optimizer = torch.optim.Adam(
                    [p for p in self.pipe.transformer.parameters() if p.requires_grad],
                    lr=LORA_LR,
                )
            optimizer.zero_grad()
            z0 = torch.cat([self.z0]*batch_size)
            with torch.enable_grad():
                for i in ptqdm(range(num_train_steps*int(simulated_batch_size/batch_size)), "Training"):
                    noise = torch.randn_like(z0)
                    sigmas = logit_sampler(batch_size = batch_size, dtype = DTYPE)
                    t=torch.tensor(sigmas*1000,device=DEVICE, dtype = DTYPE)
                    sigmas = sigmas.view(batch_size,1,1,1)
                    noised_latents = (1.0 - sigmas) * z0 + sigmas * noise
                    target_vf = noise - z0
                    predicted_vf = self._transformer(
                            hidden_states = noised_latents,
                            timestep = t,
                            encoder_hidden_states = prompt_embeds[1:],
                            txt_ids = text_ids
                    )
                    loss = torch.nn.functional.mse_loss(predicted_vf, target_vf)
                    loss.backward()

                    if (i+1) % simulated_batch_size == 0:
                        optimizer.step()
                        optimizer.zero_grad()

        zts = [self.z0]
        self.num_inversion_steps = num_inversion_steps
        # klein's own schedule (pipeline_flux2_klein): resolution-dependent shift.
        self.pipe.scheduler.set_timesteps(
            sigmas=np.linspace(1.0, 1 / num_inversion_steps, num_inversion_steps),
            mu=compute_empirical_mu(image_seq_len=self.latent_ids.shape[1], num_steps=num_inversion_steps),
        )
        self.timesteps = self.pipe.scheduler.timesteps.to(DEVICE)
        self.sigmas = self.pipe.scheduler.sigmas
        self.inversion_timesteps = torch.cat([torch.tensor([0.0],device=DEVICE),self.timesteps.flip(0)[:-1]])
        self.inversion_sigmas = self.sigmas.flip(0)
        latent = self.z0.clone()

        do_cfg = cfg > 1
        for i,t in enumerate(ptqdm(self.inversion_timesteps, "Inverting")):
            model_input = torch.cat([latent]*2) if do_cfg else latent
            timestep = t.expand(model_input.shape[0])
            vf_pred = self._transformer(
                hidden_states = model_input,
                timestep = timestep,
                encoder_hidden_states = prompt_embeds if do_cfg else prompt_embeds[1:],
                txt_ids = text_ids
            )
            if do_cfg:
                vf_pred_neg, vf_pred_prior = vf_pred.chunk(2)
                vf_pred = vf_pred_neg + cfg*(vf_pred_prior-vf_pred_neg)
            latent += (self.inversion_sigmas[i+1]-self.inversion_sigmas[i])*vf_pred
            zts.append(latent.detach().clone())

        self.zts_ref = zts[::-1] 
        self.original_zts = zts[::-1] 
        self.prev_prompt = prompt

    @torch.no_grad()
    def edit(
            self,
            prompt,
            neg_prompt,
            concept="",
            num_skipped_steps=5,
            kernel_size=15,
            remove=True,
            block_idx=2,  # of klein's 5 double-stream blocks, the ones with separate text/image projections
            show_mask=True,
            idx_t_mask = None,
            do_gaussian_blur = True,
            pasting_cutoff = 0,
            cfg = 4,
            do_masking = False
        ):

        if idx_t_mask is None:
            idx_t_mask = int(self.num_inversion_steps/5)
        if remove is not True and  idx_t_mask <= num_skipped_steps:
            idx_t_mask = num_skipped_steps

        do_cfg = cfg > 1

        self.last_num_skipped_steps = num_skipped_steps
        prompt_embeds,text_ids = self._prepare_prompt_embeds(prompt,neg_prompt)
        timesteps = self.timesteps[num_skipped_steps:]
        sigmas = self.sigmas[num_skipped_steps:]
        zts_ref = self.zts_ref[num_skipped_steps:]        
        zT = zts_ref[0]

        if do_masking:
            if remove:
                zt_for_mask = self.zts_ref[idx_t_mask]
                t = self.timesteps[idx_t_mask]
                prompt_embeds_for_mask, text_ids_for_mask = self._prepare_prompt_embeds(self.prev_prompt,neg_prompt)
                indexes = self._get_indexes(self.prev_prompt,concept)
                self._plug_attn_map_hook(block_idx)
            else:
                latent = zT.clone()
                for i,t in enumerate(timesteps[:idx_t_mask-num_skipped_steps]):
                    model_input = torch.cat([latent]*2) if do_cfg else latent
                    timestep = t.expand(model_input.shape[0])
                    vf_pred = self._transformer(
                            hidden_states = model_input,
                            timestep = timestep,
                            encoder_hidden_states = prompt_embeds if do_cfg else prompt_embeds[1:],
                            txt_ids = text_ids
                    )
                    if do_cfg:
                        vf_pred_neg, vf_pred_prior = vf_pred.chunk(2)
                        vf_pred = vf_pred_neg + cfg*(vf_pred_prior-vf_pred_neg)
                    latent += (sigmas[i+1]-sigmas[i])*vf_pred
                t = timesteps[idx_t_mask-num_skipped_steps]
                zt_for_mask = latent.clone()
                prompt_embeds_for_mask, text_ids_for_mask = prompt_embeds, text_ids
                indexes = self._get_indexes(prompt,concept)
                self._plug_attn_map_hook(block_idx)
            mask = self._compute_mask(
                latent=zt_for_mask,
                t=t,
                prompt_embeds=prompt_embeds_for_mask,
                text_ids=text_ids_for_mask,
                indexes=indexes,
                kernel_size=kernel_size,
                do_gaussian_blur=do_gaussian_blur
            )
            del prompt_embeds_for_mask, text_ids_for_mask
            if show_mask:
                import matplotlib.pyplot as plt
                plt.imshow(mask.float().cpu())
                plt.show()

        new_zts_ref = [zT]
        latent = zT.clone()
        for i,t in enumerate(ptqdm(timesteps, "Editing")):
            model_input = torch.cat([latent]*2) if do_cfg else latent
            timestep = t.expand(model_input.shape[0])
            vf_pred = self._transformer(
                    hidden_states = model_input,
                    timestep = timestep,
                    encoder_hidden_states = prompt_embeds if do_cfg else prompt_embeds[1:],
                    txt_ids = text_ids
            )
            if do_cfg:
                vf_pred_neg, vf_pred_prior = vf_pred.chunk(2)
                vf_pred = vf_pred_neg + cfg*(vf_pred_prior-vf_pred_neg)
            latent += (sigmas[i+1]-sigmas[i])*vf_pred
            if self.mask is not None:
                latent = latent * self.mask + zts_ref[i+1] * (1 - self.mask)
            if (i < self.num_inversion_steps - pasting_cutoff - num_skipped_steps) and do_masking:
                latent = latent * mask.to(DEVICE, DTYPE) + zts_ref[i+1] * (1 - mask.to(DEVICE, DTYPE))
            new_zts_ref.append(latent)

        self.tmp_zts = new_zts_ref
        self.tmp_prompt = prompt

        self.pipe.vae.to(DEVICE)
        latents_bn_mean = self.pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(latent.device, latent.dtype)
        latents_bn_std = torch.sqrt(self.pipe.vae.bn.running_var.view(1, -1, 1, 1) + self.pipe.vae.config.batch_norm_eps).to(
            latent.device, latent.dtype
        )
        latents_rescaled = self.pipe._unpatchify_latents(latent * latents_bn_std + latents_bn_mean)
        image = self.pipe.vae.decode(latents_rescaled, return_dict=False)[0]
        edited = self.pipe.image_processor.postprocess(image, output_type='pil')[0]
        self.pipe.vae.cpu()

        return edited   

    def validate_edit(self):
        self.zts_ref = self.original_zts[:self.last_num_skipped_steps]+self.tmp_zts
        self.prev_prompt = self.tmp_prompt

    def _reset_transformer(self):
        self.attn.clear()
        del self.pipe.transformer
        empty_cache()
        gc.collect()
        self.pipe.transformer = deepcopy(self.transformer_copy).to(DEVICE)

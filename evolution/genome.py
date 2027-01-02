"""
Latent noise for diffusion model input. Can be mutated to change the configuration.
"""

import random
from util.caption_sources import RULE_BASED_CAPTION_KEY
import torch
import util.common_settings as common_settings

MUTATE_MAX_STEP_DELTA = 10
MUTATE_MAX_GUIDANCE_DELTA = 1.0
MUTATE_MAX_SEGMENTS_DELTA = 1
MUTATE_MAX_WIDTH_DELTA = 2

SEED_CHANGE_RATE = 0.1
LATENT_NOISE_SCALE = 0.1

genome_id = 0
mutate_width = True

def disable_width_mutation():
    global mutate_width
    mutate_width = False

def display_embeddings(embeds):
    if embeds == None:
        return "None"
    else:
        return "Numeric Embeddings"

def perturb_latents(latents):
    return latents + LATENT_NOISE_SCALE * torch.randn_like(latents)
    
class LatentGenome:
    """A Mario level candidate whose caption and adherence score use rule-based captions."""
    def __init__(self, width, seed, steps, guidance_scale, randomize = True, parent_id = None, strength = 0.0, latents = None, scene = None, prompt = None, negative_prompt = None, caption = None, num_segments = 1):

        self.num_segments = num_segments
        self.width = width
        self.seed = seed
        self.num_inference_steps = steps
        self.guidance_scale = guidance_scale
        self.strength = strength
        self.latents = latents
        self.scene = scene
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.caption = caption
        # Caption adherence score (prompt vs the generated scene's caption), set
        # in generate_image. None when there is no prompt to score against.
        self.score = None

        if randomize:
            # Randomize all aspects of picture. Seed will drastically change it
            self.set_seed(random.getrandbits(64))
            self.change_inference_steps(random.randint(-MUTATE_MAX_STEP_DELTA, MUTATE_MAX_STEP_DELTA))
            self.change_guidance_scale(random.uniform(-MUTATE_MAX_GUIDANCE_DELTA, MUTATE_MAX_GUIDANCE_DELTA))
        
        global genome_id
        self.id = genome_id
        genome_id += 1
        self.parent_id = parent_id
        self.image = None

    def set_image(self, image):
        """ save phenotype so code does not have to regenerate """
        self.image = image

    def set_seed(self, new_seed):
        self.seed = new_seed 

    def change_inference_steps(self, delta):
        self.num_inference_steps += delta
        self.num_inference_steps = max(1, self.num_inference_steps) # do not go below 1 step

    def change_guidance_scale(self, delta):
        self.guidance_scale += delta
        self.guidance_scale = max(1.0, self.guidance_scale) # Do not go below 1.0

    def __str__(self):
        return (
            f"DiffusionGenome(width={self.width},\n"
            f"id={self.id},\n"
            f"parent_id={self.parent_id},\n"
            f"seed={self.seed},\n"
            f"steps={self.num_inference_steps},\n"
            f"guidance={self.guidance_scale},\n"
            f"strength={self.strength},\n"
            f"scene={self.scene},\n"
            f"latents={display_embeddings(self.latents)},\n"
            f"caption={self.caption},\n"
            f"score={self.score},\n"
            f"prompt={self.prompt},\n"
            f"negative_prompt={self.negative_prompt},\n"
            f"width={self.width},\n"
            f"num_segments={self.num_segments})"
        )
    
    def metadata(self):
        return {
            "width" : self.width,
            "id" : self.id,
            "parent_id" : self.parent_id,
            "seed" : self.seed,
            "num_inference_steps" : self.num_inference_steps,
            "guidance_scale" : self.guidance_scale,
            "strength" : self.strength,
            "scene" : self.scene,
            "latents" : self.latents,
            "prompt" : self.prompt,
            "negative_prompt" : self.negative_prompt,
            RULE_BASED_CAPTION_KEY: self.caption,
            "score" : self.score,
            "num_segments" : self.num_segments
        }

    def mutate(self):
        if random.random() < SEED_CHANGE_RATE:
            # will be a big change
            self.set_seed(random.getrandbits(64))
        else:
            # Should be a small change
            self.change_inference_steps(random.randint(-MUTATE_MAX_STEP_DELTA, MUTATE_MAX_STEP_DELTA))
            self.change_guidance_scale(random.uniform(-MUTATE_MAX_GUIDANCE_DELTA, MUTATE_MAX_GUIDANCE_DELTA))
            self.change_segments(random.randint(-MUTATE_MAX_SEGMENTS_DELTA, MUTATE_MAX_SEGMENTS_DELTA))
            self.change_width(random.randint(-MUTATE_MAX_WIDTH_DELTA, MUTATE_MAX_WIDTH_DELTA))
            self.latents = perturb_latents(self.latents)
            
    def change_width(self, delta):
        """Change the width of the genome and adjust latents accordingly."""
        # Does not work for GAN
        if not mutate_width:
            return # Exit early

        # A width divisible by 4 is required by the unconditional model
        # because it has two downsampling layers with a stride of 2.
        # At least, this is the default configuration. Different architectures
        # would result in different requirements.
        # Long-term, I should consider fixing the unconditional pipeline
        # by sufficiently padding the inputs and cropping out the excess
        # at the end.
        new_width = self.width + 4*delta

        # Clip new_width to the range [16, 64]
        new_width = max(common_settings.MARIO_WIDTH, min(new_width, common_settings.MARIO_WIDTH*4))

        # Adjust latents to match the new width
        if self.latents is not None:
            _, num_channels, height, current_width = self.latents.shape
            if new_width < current_width:
                # Chop off excess width
                self.latents = self.latents[:, :, :, :new_width]
            elif new_width > current_width:
                # Expand width with random values
                additional_width = new_width - current_width
                random_values = LATENT_NOISE_SCALE * torch.randn((1, num_channels, height, additional_width), device=self.latents.device)
                self.latents = torch.cat((self.latents, random_values), dim=3)

            # Perturb latents after resizing
            self.latents = perturb_latents(self.latents)

        self.width = new_width

    def change_segments(self, delta):
        self.num_segments += delta
        self.num_segments = max(1, self.num_segments)

    def mutated_child(self):
        child = LatentGenome(
            self.width,
            self.seed,
            self.num_inference_steps,
            self.guidance_scale,
            False,
            self.id,
            self.strength,
            self.latents,
            self.scene,
            self.prompt,
            self.negative_prompt,
            self.caption,
            self.num_segments
        )
        child.mutate()
        return child

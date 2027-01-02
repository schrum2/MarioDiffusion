# Mega Man Diffusion

Generate Mega Man level scenes with a diffusion model conditioned on text input.
These instructions focus on using VGLC data to train a diffusion model to create Mega Man levels. The same workflow applies to both the simplified Mega Man tileset (`MM-Simple`) and the fuller tileset (`MM-Full`), which share the same dataset structure and training pipeline. The simplified tileset groups enemies into a single common tile, making it comparable in complexity to Mario, while the full tileset preserves the richer Mega Man tile variety. Mega Man levels are also a bit more complex because they progress not only from left to right, but sometimes vertically as well.
This code will allow you to train a diffusion model that generates Mega Man scenes, and combine them into levels that are playable in [Mega Man Maker](https://megamanmaker.com/).
These instructions assume you have followed the basic setup instructions in the main [README](../README.md) first.

## Batch Files

Our code was developed on Windows machines, so we have made extensive use of batch files for convenience. However, these will not work on Linux/Mac systems. The Python scripts that are called from these batch files should work on any system, though this has not been fully tested. The instructions below describe how to use the batch files and certain Python scripts, but you can look in the batch files to execute individual commands as needed.

## Create datasets

Data for training Mega Man models 
is not in the repo, but it can easily be constructed using
data from [my forked copy of TheVGLC](https://github.com/schrum2/TheVGLC).
Note that the following
command should be executed in the parent directory of the `MarioDiffusion` repository so that
the directories for `MarioDiffusion` and `TheVGLC` are next to each other in the same directory:
```
git clone https://github.com/schrum2/TheVGLC.git
```
Once you have my version of `TheVGLC` and `MarioDiffusion`, go into the `Game_MM/BATCH` sub-directory in the
`MarioDiffusion` repo for Mega Man batch files.
```
cd MarioDiffusion
cd Game_MM
cd BATCH
```
Next, run a batch file to create datasets from the VGLC data using both the Full and Simple tileset. 
For each tileset, this batch file call will create
a json data set of level scenes from Mega Man 1 levels in the VGLC data. Note that the  
top 2 rows of each scene are filled with blank space to extend
the height from 14 to 16, which is suitable for the diffusion
models we train.
Afterwards, the batch file will create captions for the dataset, a tokenizer for the data, random test captions for later evaluation, and finally splits the data into training, validation, and testing json files. 
Run this command:
```
MM-data.bat
```
Now you can browse level scenes and their captions with a command like this (the first json file can be replaced by any levels and captions json file in datasets):
```
python ascii_data_browser.py Game_MM/DATA/MM-Simple_LevelsAndCaptions-regular.json MM-Simple
```
This is not required, but will give you insight into the data. Any reference to MM-Simple 
can be replaced with MM-Full to use the full tileset data instead.

## Complete training and evaluation sequence

For deterministic captions, the batch file selects `checkpoint-best` by validation
caption adherence. LLM-only training selects by validation loss. When deterministic and
LLM captions are mixed, adherence is plotted for deterministic captions, but checkpoint
selection and early stopping use validation loss. Direct `train_diffusion.py` runs follow
the same defaults; use `--best_model_criterion val_loss` to select by loss during
deterministic-only training. With validation, loss and both conditional CLIP scores are
plotted. Without validation, these scores and best-model selection are unavailable; the
final model uses the last weights. Early stopping and the plateau learning-rate scheduler
require validation.

When a best checkpoint is selected, the output directory loads it by default. `best_model_info.json` records its
zero-based epoch, criterion, and validation metrics at that epoch. Use `checkpoint-last`
inside the output directory as `--model_path` to load the last completed model instead.

To train a text conditional diffusion model for the Mega Man tileset workflow, you should go to the batch directory first. The same commands work for both `MM-Simple` and `MM-Full`; simply swap the game argument to use the desired tileset.
```
cd batch
```
Once here, you can train both a text encoder and its corresponding diffusion model back to back with a single command like this:
```
train-diffusion.bat 0 MM-Simple regular MM-Simple MLM
```
This is the exact same batch file used to train models for Mario.
You'll see that after training, extra evaluation of the produced model is carried out.

The core training steps that occur in the batch file are the training of the text encoder and the diffusion model.
Masked language modeling is used to train the text embedding model. 
The following command line will train a text embedding model based on the Mega Man data created before:
```
python train_mlm.py --epochs 300 --save_checkpoints --json Game_MM/DATA/MM-Simple_LevelsAndCaptions-regular-train.json --val_json Game_MM/DATA/MM-Simple_LevelsAndCaptions-regular-validate.json --test_json Game_MM/DATA/MM-Simple_LevelsAndCaptions-regular-test.json --pkl Game_MM/DATA/MM-Simple_Tokenizer-regular.pkl --output_dir MM-Simple-MM-Simple-MLM-regular-seed0 --seed 0
```
After training the text embedding model, you can train a diffusion model conditioned on text embeddings from the descriptive captions:
```
python train_diffusion.py --save_image_epochs 20 --text_conditional --output_dir MM-Simple-MM-Simple-conditional-regular-seed0 --num_epochs 500 --json Game_MM/DATA/MM-Simple_LevelsAndCaptions-regular-train.json --val_json Game_MM/DATA/MM-Simple_LevelsAndCaptions-regular-validate.json --pkl Game_MM/DATA/MM-Simple_Tokenizer-regular.pkl --mlm_model_dir MM-Simple-MM-Simple-MLM-regular-seed0 --plot_validation_caption_score --seed 0
```
You can also train a Mega Man model using a pre-trained text encoder instead of training your own MLM transformer.
Here is the easy way to launch the training and evaluation with a batch file:
```
train-diffusion.bat 0 MM-Simple regular MM-Simple MiniLM multiple
```
This command trains one diffusion model that uses `MiniLM` as its text model, and the `multiple` parameter means that individual phrases from the Mega Man captions each get their own embedding vector. You can replace this with `single` to embed each caption with a single vector, and you can also swap `MiniLM` with `GTE` or other models mentioned in the batch file.
You can also use the `train_diffusion.py` script directly to train a model however you like.

## Generate levels from text-conditional diffusion model

These options are similar to what you can do with Mario levels.
To generate unconditional levels (not based on text embeddings), use this batch file:
```
batch\run_diffusion_multi.bat MM-Simple-MM-Simple-conditional-regular-seed0 regular MM-Simple
```
This creates both small and long level samples. Creating small unconditional level scenes can be done with this command:
```
python run_diffusion.py --model_path MM-Simple-MM-Simple-conditional-regular-seed0 --num_samples 100 --save_as_json --output_dir MM-Simple-MM-Simple-conditional-regular-seed0-unconditional-samples --game MM-Simple
```
Captions will be automatically assigned to the levels, and you can browse that data with this command:
```
python ascii_data_browser.py MM-Simple-MM-Simple-conditional-regular-seed0-unconditional-samples\all_levels.json MM-Simple
```
But to actually provide captions to guide the level generation, use this command
```
python text_to_level_diffusion.py --model_path MM-Simple-MM-Simple-conditional-regular-seed0 --game MM-Simple
```
Similarly, the GUI used with Mario can also be used with Mega Man, like so:
```
python interactive_tile_level_generator.py --model_path MM-Simple-MM-Simple-conditional-regular-seed0 --load_data Game_MM/DATA/MM-Simple_LevelsAndCaptions-regular.json --game MM-Simple
```
However, there are some new options here that are specific to Mega Man. If you add several generated level scenes
to a constructed level, you can then click the button to Build a Mega Man level, which will bring up a 2D grid
layout where you can layout the scenes into a complete level. 

![ArrangeMegaManMap.png](Building Mega Man Level)

You can even choose to play this constructed level
in [Mega Man Maker](https://megamanmaker.com/) if you have it installed.

You can also interactively evolve level scenes in the latent space of the conditional model:
```
python evolve_interactive_conditional_diffusion.py --model_path MM-Simple-MM-Simple-conditional-regular-seed0 --game MM-Simple
```

## Train unconditional diffusion models

To train an unconditional diffusion model without any text embeddings, run this batch file:
```
cd batch
train-diffusion.bat 0 MM-Simple none MM-Simple
```

## Generate levels from unconditional model

Just like with the text conditional model, you can get level samples from the batch file or a seperate command.
```
batch\run_diffusion_multi.bat MM-Simple-MM-Simple-unconditional-seed0 regular MM-Simple
```
As before, to get more control, you can simply run this from the command line
```
python run_diffusion.py --model_path MM-Simple-MM-Simple-unconditional-seed0 --num_samples 100 --save_as_json --output_dir MM-Simple-MM-Simple-unconditional-seed0-unconditional-samples --game MM-Simple
```
View the saved levels in the data browser
```
python ascii_data_browser.py MM-Simple-MM-Simple-unconditional-seed0-unconditional-samples\all_levels.json MM-Simple
```
Interactively evolve level scenes in the latent space of the unconditional model:
```
python evolve_interactive_unconditional_diffusion.py --model_path MM-Simple-MM-Simple-unconditional-seed0 --game MM-Simple
```
Note that the Mega Man Level editor can also be invoked from the interactive evolution interface.

## Train Generative Adversarial Network (GAN) model

GANs can also be trained for Mega Man. Just use this batch file:
```
cd batch
train-wgan.bat 0 MM-Simple MM-Simple
```

## Generate levels from GAN

Create samples from the final GAN with this command (assuming the batch file hasn't already)
```
python run_wgan.py --model_path MM-Simple-MM-Simple-wgan0\final_models\generator.pth --num_samples 100 --output_dir MM-Simple-MM-Simple-wgan0-samples --save_as_json --game MM-Simple
```
View the saved levels in the data browser
```
python ascii_data_browser.py MM-Simple-MM-Simple-wgan0-samples\all_levels.json MM-Simple
```
Interactively evolve level scenes in the latent space of the GAN model:
```
python evolve_interactive_wgan.py --model_path MM-Simple-MM-Simple-wgan0\final_models\generator.pth --game MM-Simple
```

## Training with Tile Embedding Models

As with Mario, we also experimented with tile embedding models in Mega Man. The process is similar to Mario, and thus the description here is simpler. The main thing you need to do first is create the training set by running the right batch file:
```
cd Game_MM
cd BATCH
MM-Simple-tile3x3-data.bat
```
Once this dataset exists, along with the datasets defined above, you can train a diffusion model that uses tile embeddings. As with Mario, the `train-diffusion.bat` file will train the embedding model first if invoked properly. Here is an example:
```
train-diffusion.bat 0 MM-Simple regular MM-Simple MLM single block2vec 8
```
See the Mario README for more.

## LLM-Generated Captions

Instead of the deterministic captions from `MM_create_ascii_captions.py`, you can choose to caption levels or scenes with an LLM. This process produces multiple diverse natural-language captions per sample, grounded on pre-computed structural metadata about the scene. Here is a command that uses Ollama with the local LLM `qwen3.5:9b` to create captions for the `MM-Full` dataset.
```
python llm_ascii_to_caption.py --levels Game_MM\DATA\MM-Full_LevelsAndCaptions-regular.json --game MM-Full --llm ollama --model qwen3.5:9b --output Game_MM\DATA\MM-Full_LevelsAndCaptions-llm.json --num_captions 5
```
The process takes a while to run, in part because each sample gets `--num_captions` number of captions, and there is error checking with retry attempts if the LLM fails to provide the correct number of captions or the results have other structural issues. If you only want to caption a few samples for the sake of testing, then the `--limit` parameter can be used. Note that the output from the command above will be a copy of the `--levels` json input, but with the additional captions added. As a result, it is possible to add captions generated by various different LLMs to the same data through repeated use of the `llm_ascii_to_caption.py` script. For example, this next command adds captions from `gemma4:12b` (though you might prefer to generate a new json file rather than directly overwrite the original):
```
python llm_ascii_to_caption.py --levels Game_MM\DATA\MM-Full_LevelsAndCaptions-llm.json --game MM-Full --llm ollama --model gemma4:12b --output Game_MM\DATA\MM-Full_LevelsAndCaptions-llm.json --num_captions 5
```
It is also possible to generate a brand new json dataset from the original VGLC levels (using `--levels ..\TheVGLC\MegaMan\Enhanced`), though this approach assigns a single caption to each complete level (each txt file from the VGLC) rather than to individual scenes. 

Regardless of how the data is created, it is recommended that you use `split_data.py` afterward to create training, validation, and test splits. Here is what that would look like for the `Game_MM\DATA\MM-Full_LevelsAndCaptions-llm.json` file above: 
```
python split_data.py --json_file Game_MM\DATA\MM-Full_LevelsAndCaptions-llm.json --train_pct 0.9 --val_pct 0.05 --test_pct 0.05 --seed 42 --game MM-Full
```
Once these datasets are made, you can train diffusion models with them. Note that training an MLM text embedding model would not make sense for these datasets. A pre-trained text encoder capable of handling arbitrary sentences should be used. This example uses CLIP, assuming that the training samples have been assigned captions from both `gemma4:12b` and `qwen3.5:9b`:
```
python train_diffusion.py --save_image_epochs 20 --text_conditional --output_dir MM-Full-MM-Full-conditional-CLIP-single-llm-captions5-seed0 --num_epochs 500 --json Game_MM/DATA/MM-Full_LevelsAndCaptions-llm-train.json --val_json Game_MM/DATA/MM-Full_LevelsAndCaptions-llm-validate.json --best_model_criterion val_loss --plot_clip_score --seed 0 --game MM-Full --pretrained_language_model "sentence-transformers/clip-ViT-L-14" --captions_per_key 5 --caption_source_keys gemma4:12b_captions qwen3.5:9b_captions
```
However, this can also be accomplished using the `train-diffusion.bat` batch file:
```
train-diffusion.bat 0 MM-Full llm MM-Full CLIP single none 0 500 5 yes yes gemma4:12b_captions qwen3.5:9b_captions
```
This command uses validation loss to select the best checkpoint and skips rule-based caption adherence for LLM captions. It also runs the evaluation script using the requested caption sources. Specifically, the code uses the pretrained VLM CLIP to assess the results in two ways. The image-CLIP score is the result of taking a real game scene that has an LLM-generated caption, and comparing it to a scene generated with the diffusion model using that same caption. Specifically, the images that result from rendering the game scenes are embedded into vectors using CLIP, and the two vectors are compared in terms of cosine similarity, so that higher values closer to 1.0 indicate a high degree of similarity. We also use a text-CLIP score that is the result of embedding the caption text as a vector, and comparing that vector to the embedding vector of the model-generated image, also using cosine similarity. Approaches like this are fairly standard in analyzing AI-generated images, but need to be used with caution in this domain, as CLIP was primarily trained on real-world images rather than video game level scenes. The quality of the captions themselves is also important to take into consideration.

In fact, to get a sense of how good CLIP thinks the LLM generated captions are, you can use a command like this:
```
python evaluate_caption_adherence.py --json Game_MM\DATA\MM-Full_LevelsAndCaptions-llm.json --game MM-Full --evaluate_dataset --save_as_json --output_dir MM-Full-llm-clip_eval_test --caption_source_keys gemma4:12b_captions qwen3.5:9b_captions
```
This computes the text-CLIP comparison score between level scenes in a dataset and its associated captions, which means it can be applied to the original training data as well as model-generated scenes.

It is also possible to use commercial LLMs to generate captions for a dataset, but this is discussed more in the context of level scenes from Mega Man Maker, which you can read about [here](../Game_MMLV/README.md).






















The `--llm` parameter picks the LLM source: `ollama` runs a local model (default), while `claude`, 


`gemini`,    (TODO)



and `openai` call their respective APIs and require an API key 


in `.env`. (WHAT?)


`--levels` accepts either a JSON dataset from `create_megaman_json_data.py` or a directory of VGLC-ASCII `.txt` files. `--model` overrides the per-source default model (qwen3.5:9b for Ollama, Sonnet 4.6 for Claude, GPT-5.1 for OpenAI), and `--limit` caps how many scenes are captioned.

Example usage that captions the complete levels in the VGLC:



python llm_ascii_to_caption.py --levels ..\TheVGLC\MegaMan\Enhanced --game megaman --llm ollama --output datasets\MM_LevelsAndLLMCaptions-full.json


```
python llm_ascii_to_caption.py --levels Game_MM\DATA\MM-Full_LevelsAndCaptions-regular.json --game megaman --llm ollama --output datasets\SCENES_MM_ScenesAndLLMCaptions-full.json
```





### Training Models with LLM Captions
 
 To create a LLM-captioned dataset and train a conditional diffusion model with it, you can call `train-conditional-llm.bat`. It builds the level dataset with `create_megaman_json_data.py`, captions it with `llm_ascii_to_caption.py`, splits the result into train/validate/test sets, then trains a text-conditional diffusion model on the LLM captions using a general-purpose pretrained text encoder (from Hugging Face). 
```bash
cd MM_Batch
train-conditional-llm.bat 0 MiniLM [split]
```

It takes an optional seed (defaults to `0`), a pretrained text encoder (`MiniLM`, `GTE`, `CLIP`, or `T5`, defaults to `MiniLM`), and an optional `split` flag that gives each caption sentence its own embedding vector.










## Mega Man Maker

[Mega Man Maker](https://github.com/schrum2/MarioDiffusion/tree/dev_alaaAlmzayen/megaman)


















LAST CITATION


## Citation

Our work with Mega Man is not yet published and is ongoing, but if you use this code in the meantime, please cite this repo like so:

```bibtex
@misc{schrum:megamandiffusion,
  author       = {Schrum, Jacob and Kilday, Olivia and Wilson, Fletcher and Almzayen, Alaa},
  title        = {Mega Man Diffusion},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/schrum2/MarioDiffusion}},
  note         = {Mega Man code in the MarioDiffusion repository}
}
```

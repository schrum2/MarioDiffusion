# Mario Maker Diffusion

These instructions deal with Mario levels designed for Mario Maker 1 and 2.

MORE INTRO

Once you have followed instructions here to create datasets based
on Mario Maker levels, 

HOW TO TRAIN

As always, you should follow the basic setup instructions in the main [README](../README.md) first.

## Batch Files

Our code was developed on Windows machines, so we have made extensive use of batch files for convenience. However, these will not work on Linux/Mac systems. The Python scripts that are called from these batch files should work on any system, though this has not been fully tested. The instructions below describe how to use the batch files and certain Python scripts, but you can look in the batch files to execute individual commands as needed.

## Create datasets: Deterministic Captions

The data that we train on comes from Mario Maker 2. GitHub user [TheGreatRambler](https://github.com/TheGreatRambler) 
made a repository [MariOver](https://github.com/TheGreatRambler/MariOver) that allows these levels to be extracted
in a comprehensible format. Furthermore, a large dataset of these levels was stored by TheGreatRambler in this 
[HuggingFace repository](https://huggingface.co/datasets/TheGreatRambler/mm2_level). Our code actually extracts
the levels from this repository and manipulates it into a format suitable for training. The easiest way to start
this process is to run our batch files. First:
```
cd Game_MM2
cd BATCH
MM2-extract.bat 10000 10
```
The 10000 is the number of levels that will be downloaded and processed, and 10 is the minimum number of "likes" 
the levels needs to have received to be considered worthy of processing. Because of the wide range of quality
in Mario Maker levels, we did not think it was appropriate to train on data from all available levels.
This batch file goes through the steps of downloading `.bcd` files of Mario Maker 2 levels into
`Game_MM2\LEVELS\bcd`, and then converting those levels to a `.json` format that is easier to process.
Those `.json` files are stored in `Game_MM2\LEVELS\json` while a visualization of every downloaded level is
saved into `Game_MM2\LEVELS\images`. Finally, the `.json` files are converted into 2D ASCII text grids which
are stored in `Game_MM2\LEVELS\ascii`.

The next major step of the process involved another batch file which extracts scenes from this ASCII representation
and stores them into the `.json` format used for training data with all other games supported by this repo.
The code also assigns simple deterministic captions pointing out the presence and quantity of different
entities, generates random test captions based on this simplistic caption scheme, and creates a train/validate/test
split of the data. To carry out all of these steps, launch this batch file (still inside `Game_MM2\BATCH`):
```
cd Game_MM2
cd BATCH
MM2-data.bat
```
The `.json` files produced by this are in `Game_MM2\DATA`. The collection of all samples is in `MM2_LevelsAndCaptions-regular.json` and the train/validate/test split files have similar names.

## Train diffusion on deterministic captions

Once this dataset is created, commands similar to those used with other games are supported. For example,
here is a command to train an MLM text encoder that is then used to train a diffusion model on the deterministic
captions:
```
cd batch
train-diffusion.bat 0 MM2 regular MM2 MLM
```

## LLM-Generated Captions

### Checkpoint selection and performance

Choose the batch file's caption type to match the training data: `regular`, `absence`,
and `negative` train on rule-based captions; `llm` trains only on the specified LLM source
keys; and `mixed` combines those keys with the same rule-based caption. The shared field is
`rule_based_caption`; older datasets with `caption` are supported too. `absence` reads
the `-absence` dataset, `regular` and `negative` read `-regular`, and `llm` and `mixed`
read `-llm`. Rule-based phrases are shuffled during training when `--augment` is
enabled; LLM captions are always used verbatim. `num_captions` caps each LLM source and
selects that many rule-based phrase-order shuffles, so a single rule-based caption
can be combined with any number of LLM captions.

Deterministic captions are scored by default when validation is available. If LLM captions
are also used, adherence scores are plotted for the deterministic captions only, but the
best checkpoint and early stopping always use validation loss. LLM-only training uses
validation loss and does not compute rule-based caption adherence. For direct
`train_diffusion.py` runs, combine `--caption_source_keys <llm-key...>` with
`--include_rule_based_caption` for mixed training; set
`--best_model_criterion val_loss` when LLM sources are included. When validation data is
provided, conditional training also tracks and plots text-image and scene-image CLIP
similarity, and validation loss is plotted at every validation check.
Without validation, these scores and best-model selection are unavailable; the final
model uses the last weights. Early stopping and the plateau scheduler require validation.

When a best checkpoint is selected, the output directory loads it by default. `best_model_info.json` records
its zero-based epoch, criterion, and metrics at that epoch. Use `checkpoint-last` inside
the output directory as `--model_path` to load the last completed model instead. On
resuming an older run without compatible selection metadata, best tracking restarts at
the next validation.

Though models can be trained with the deterministic captions, we can also make more complex captions with the aide of LLMs.
The process of assigning captions to scenes using LLMs is similar to what is possible with Mega Man Maker scenes,
as described [HERE](../Game_MMLV/README.md). Here is how you would assign captions to Mario Maker 2 scenes
using `qwen3.5:9b`:
```
python llm_ascii_to_caption.py --levels Game_MM2\DATA\MM2_LevelsAndCaptions-regular.json --game MM2 --llm ollama --model qwen3.5:9b --output Game_MM2\DATA\MM2_LevelsAndCaptions-llm.json --num_captions 5
```
If you have access to several machines, each running their own local LLM, you can split a single captioning run across them with the `--shard-index` and `--shard-count` parameters. Every machine runs the exact same command, differing only in `--shard-index`. For example, to split the `qwen3.5:9b` run above across 3 machines, you'd run this on the first machine:
```
python llm_ascii_to_caption.py --levels Game_MM2\DATA\MM2_LevelsAndCaptions-regular.json --game MM2 --llm ollama --model qwen3.5:9b --output Game_MM2\DATA\MM2_LevelsAndCaptions-llm.json --num_captions 5 --shard-index 0 --shard-count 3
```
and separate runs with `--shard-index` values of 1 and 2 on different machines. Each machine only captions the scenes assigned to its shard, and each writes its own checkpoint file: `MM2_LevelsAndCaptions-llm.shard0of3.jsonl`, `MM2_LevelsAndCaptions-llm.shard1of3.jsonl`, and `MM2_LevelsAndCaptions-llm.shard2of3.jsonl`. Crash recovery works per shard, so any one machine can be resumed independently of the others.

Once every shard has finished, gather the three checkpoint files into one folder and run `merge_shards.py`, pointing `--shard-count` at the same number you sharded with:
```
python merge_shards.py --output Game_MM2\DATA\MM2_LevelsAndCaptions-llm.json --shard-count 3
```
This reconstructs the shard filenames the same way `llm_ascii_to_caption.py` named them, stitches the scenes back together in their original order, and writes the complete dataset to `Game_MM2\DATA\MM2_LevelsAndCaptions-llm.json`.

Splitting the work with `--shard-index`/`--shard-count` is simple, but it does mean picking a shard count up front and manually merging the results afterward. You can also make multiple machines manage the work on their own and assemble the final file automatically by using `caption_coordinator.py` and `caption_worker.py` instead. In the example below, we will actually collect captions from two different LLMs at the same time.

Start the coordinator once, on any one machine the others can reach over the network, listing all LLMs that will be used:
```
python caption_coordinator.py --levels Game_MM2\DATA\MM2_LevelsAndCaptions-regular.json --game MM2 --output Game_MM2\DATA\MM2_LevelsAndCaptions-llm.json --num_captions 5 --model ollama:qwen3.5:9b --model ollama:gemma4:12b
```
The coordinator will announce its IP address when it starts, for example, `10.117.56.119`. In that case, you would launch the following two commands on various other machines on the same network:
```
python caption_worker.py --coordinator http://10.117.56.119:8765 --llm ollama --model qwen3.5:9b
```
That is for the machines that run Qwen, and the command below is for the machines that run Gemma:
```
python caption_worker.py --coordinator http://10.117.56.119:8765 --llm ollama --model gemma4:12b
```
Once the coordinator has collected captions for all scenes using all designated LLMs, it will tell the workers that it is done.

No matter how you choose to create your captioned dataset, you should end up with a file `Game_MM2\DATA\MM2_LevelsAndCaptions-llm.json`. This file needs a train/validation/test split before you can train with `train-diffusion.bat`:
```
python split_data.py --json_file Game_MM2\DATA\MM2_LevelsAndCaptions-llm.json --train_pct 0.9 --val_pct 0.05 --test_pct 0.05 --seed 42 --game MM2
```
Once the data is split, you can use `train-diffusion.bat` like usual:
```
train-diffusion.bat 0 MM2 llm MM2 CLIP single none 0 500 5 yes yes gemma4:12b_captions qwen3.5:9b_captions
```
The dataset gets even more interesting when you add captions generated from commercial LLMs. However, using
a commercial LLM means you have to provide the appropriate API key first.

## Compare caption embeddings

After generating (or merging) the LLM-captioned dataset above, compare one LLM's
captions for each scene from the repository root. This does not require training
a diffusion model or splitting the dataset. For example:

```
python MM2_Files/evaluate_caption_embedding_similarity.py --input Game_MM2/DATA/MM2_LevelsAndCaptions-llm.json --caption_key qwen3.5:9b_captions --encoder sentence-transformers/clip-vit-b-32 --encoder t5-base --encoder sentence-transformers/all-MiniLM-L6-v2 --per_scene --output Game_MM2/DATA/qwen-caption-similarity.json
```

The first run downloads the selected pretrained encoders. Omit `--encoder` for
MiniLM only, use `--device cpu` to force CPU, and use `--limit 100` for a quick
check. Repeat the command with a different `--caption_key` and output file to
compare another LLM, preferably on the same scenes. The key is normally
`<model>_captions`, or the value supplied with `--caption-key` when generating
captions. 
By default a scene must have exactly five nonempty captions; incomplete or
malformed sets are skipped. If the dataset was generated with a different
`--num_captions`, pass that number as `--expected_captions` (at least two).
Check `scene_count` and `skipped_count`; with `--limit`, the latter counts only
entries examined before the limit was reached.

```diff
- JACOB: This next paragraph bothers me. I think `--whole_captions` should be the 
- default, but will need to think on it. Separating based on periods for the LLM 
- generated captions does not seem to make sense.
```

By default the script splits each caption on periods, embeds each nonempty phrase
using the shared diffusion text encoder, averages its normalized phrase vectors
and normalizes the result. This is a single-vector summary of the phrase
embeddings used by `--split_pretrained_sentences`, not the sequence used for
training. Use `--whole_captions` to embed each complete caption instead. In
either mode a caption remains one caption even if it has multiple sentences.
Use the same mode and encoder when comparing results.

Open the output JSON to inspect each encoder's `average_pairwise_cosine_similarity`
(the mean of the per-scene means), `average_scene_standard_deviation`, and
`standard_deviation_of_scene_averages`. Standard deviations are population
standard deviations. With `--per_scene`, each scene has numbered, separately
stored captions, all ten `pair_similarities` for five captions (e.g. `1-2`),
their `average`, and `standard_deviation`. These are cosine similarities, not
distances: higher means more similar, but neither high nor low alone establishes
caption quality or accuracy. The option makes the output large for full datasets.

```diff
- JACOB: Probably don't need to talk about the ASCII data browser here, but I
- kind of want a separate browser to look at the caption comparison results.
- Either that, and/or a way to easliy look at a summary of the results. 
- Obviously, if we create captions with both Gemma and Qwen (and others)
- we want some summary stats that compare the LLM models.
```

To see a scene alongside its captions, open the original dataset in the browser:

```
python ascii_data_browser.py Game_MM2/DATA/MM2_LevelsAndCaptions-llm.json MM2
```

Use the browser's **Jump to** field with the JSON result's zero-based
`scene_index` plus one, then select the model's caption attribute and use
**Next** to page through its captions. `scene_index` refers to the original input
even when earlier scenes were skipped.

```diff
- JACOB: Not sure what this next paragraph is talking about.
```

Optionally add `--baseline` for sampled cross-scene similarity and phrase
reordering reference scores. They are not guaranteed bounds: cross-scene captions
can be similar, and with default phrase averaging reordering gives the same
vector. The reordering reference excludes single-phrase first captions; either
reference can be `null` when it cannot be computed.

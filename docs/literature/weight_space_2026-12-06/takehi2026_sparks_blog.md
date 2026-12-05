# Source: Takehi, Teoh, Zhang and Khattab, "Sparks of Weight-Space Programming" (blog, 2026)

- URL: https://rikiyat.github.io/blog/weight-space-programming/
- Fetched: 2026-12-05T19:11:36Z (2026-12-06 00:41 IST), with curl, HTTP 200.
- Raw page, byte for byte: `takehi2026_sparks_blog.raw.html`
  (sha256 0a9b767e47662d11cfc60e1039ddcdf1ad36206c1f6c9b382de2b9405b76bc72).
- What follows is the page text, extracted from the raw HTML with a stdlib
  HTML-to-text pass. Nothing is paraphrased. Changes from the raw page:
  scripts, styles and SVG are dropped; `<d-cite key="...">` tags are written
  as `[cite: key]`; `<d-footnote>` text is written as `[footnote: ...]`;
  table cells are separated by ` | `. The interactive figures (teaser
  widgets, Figure 1 heat maps) are JavaScript and are not captured as
  pictures, only their text labels. The bibliography, which the page keeps
  in a BibTeX script block, is copied verbatim at the end.
- Not fetched: the experiment logs at github.com/RikiyaT/lm_understand-logs
  and the edited model on Hugging Face, which the post links to.

---

Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights

- Rikiya Takehi

- News

- Publications

- Blog

- Experience

- CV

- 日本語

# Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights

### Authors

Rikiya Takehi*

Jayden Teoh*

Alex Zhang

Omar Khattab

### Affiliations

MIT CSAIL

MIT CSAIL

MIT CSAIL

MIT CSAIL

### Published

November 2, 2026

            TL;DR

We find that frontier LLMs are surprisingly good at natively reading and writing neural network weights much like code, sometimes with tools such as a Python kernel and sometimes from the raw weights alone. These results show sparks of Weight-Space Programming, which may extend beyond what we’d expect from humans or conventional algorithms. This might be a big deal for both optimization and interpretability.

Just by looking at the raw weights, GPT-6 Astra can tell what a network was trained to do. And without any environment feedback, it has no trouble writing, from scratch, small game-playing networks that outplay networks trained with PPO for 100 million steps.

Likewise, asked to make Qwen3.5-0.8B better at math without gradients, Astra identifies an issue in its weights causing reasoning loops that Qwen’s own model card warns about, and fixes this by natively editing 0.016% of the weights. With the same sampling settings, this weight correction raises MATH-500 from 7.9% to 48.1% and generalizes out of the box to instruction following, raising IFEval by 3x.

All of this is possible without allowing Astra to write training loops. It uses its reasoning to figure out what each part of a neural network computes, or should compute, and changes the weights accordingly, much as a programmer reads and edits code. We call this concept Weight-Space Programming: treating the weights as a program to be read and written.

Throughout the history of deep learning, we encoded our simplistic inductive biases into tiny symbolic optimizers like Adam or Muon. This is changing: our neural network weights will soon be natively optimized by LLMs that deliberately reason about their weights.

Read

Which game was this neural network trained on?

Astra reads the 17,253 weights, with no tools

Breakout 99% confident

Fix

A trained policy never gets the car over the strip.

Astra edits 3.5% of the weights, in one shot

100% success, up from 0%

Improve

Make Qwen3.5-0.8B better at math.

7.9%

base

7.9%

Astra’s edit

Astra edits the weights in a Python kernel, with no training

48.1% on MATH-500, up from 7.9%

If you were asked to handcraft a neural network that plays Go, what would you do? If you were handed raw neural network weights and asked to predict their behavior, where would you even start? For almost any human, this is practically impossible.

Today, weights are written by optimization, by custom networks trained to write them, or by compilers from formal programs. In this post, we find that the current generation of frontier LLMs, used natively in natural language, are starting to become eerily good at understanding and crafting neural network weights around natural-language goals.

## Weight-Space Programming

For a few years now, we’ve all been using LLMs to optimize text artifacts like prompts and the programs built around them  [cite: yang2024opro,khattab2023dspy,opsahlong2024mipro,agrawal2025gepa]. More recently, we’ve started using them to optimize whole harnesses  [cite: lee2026metaharness] and the training code and hyperparameters that train ML models  [cite: karpathy2026autoresearch,reactiveoptimizers].

We often justified these methods by reference to the fact that we don’t know other principled ways to hill-climb on text artifacts, unlike for updating the weights of differentiable neural networks. After all, humans can “optimize” code by hand, for example, so it made sense to ask LLMs to do it, but they can’t “optimize” neural weights by hand, so those remained largely in the realm of symbolic algorithms.

In this post, we share very early results that allow us to argue that the paradigm of reasoning-driven optimization is now coming even for differentiable neural networks.

Weight-Space Programming is a concept that treats a network’s weights like a program written in a programming language: we read them to understand what the network computes, and write or edit them directly to change what it computes, instead of leaving them entirely to an optimizer. In this blog, the programmer is a general-purpose LLM, working from a natural-language spec without gradients, sometimes with no environment feedback at all.

In natural language, it’s becoming possible to “just ask” an LLM to natively find a hidden trait or failure inside the weights of a neural network, to fix that failure, or to write a new network from scratch. We report early, exciting results on each of these below, first on small networks and then even on real language models:

- LLMs can read neural network weights: In Experiments 1 to 3, we ask Astra questions like what game a network was trained to play, what shape is drawn by a diffusion model, and which language a small language model was trained on. In Experiment 7, we ask which of two language models was trained to be sycophantic.

- LLMs can fix neural network weights: In Experiment 4, we ask Astra to fix a network that’s failing at some physical control task. In Experiment 8, we ask it to make Qwen3.5-0.8B better at math, and its fix improves instruction following too.

- LLMs can write neural network weights from scratch: In Experiment 5, we ask Astra for networks that play three MinAtar games, and in Experiment 6, for a network that plays Go.

## Can LLMs understand model behaviors from weights?

            We start with a small-scale experiment to see if LLMs can understand the continuous weight space, which is essentially just a list of numbers.

            In our first experiments, we train some neural network with some algorithm. It would be extremely exciting if the LLM is able to tell its behavior just from the weights.

Experiment 1
### Can Astra tell which game the network was trained on just from the weights?

            We trained neural network policies with PPO to play four computer games. All four networks take the same input channels, choose from the same actions, and have exactly the same network dimensions, so that it is not able to tell unless the weights are read.

For each of these networks, we pass its raw weights into Astra as a prompt, and ask: Which game was this neural network trained on? Without revealing the options of the games we consider, Astra was still able to name the right game for all four networks. This is exciting particularly because there are so many games out there that Astra could choose from.

                Setup

- Games: our own grid versions of Breakout, Pong, Pac-Man and Freeway, all on the same 10×10 grid with the same five actions

- Network: MLP 500 → 32 → 32 → 5, tanh (17,253 weights), the same for every game

- Input: the 10×10 grid in 5 channels: agent, moving objects, reward targets, obstacles, previous frame

- Output: 5 action logits: no-op, up, down, left, right

- Training: PPO, 1 billion steps, the same settings for every game, the best of 3 seeds per game

- Astra gets: all the weights as text, and the grid and actions described without any game named

            It seems that Astra was able to work out what game each network was built to play, just from features of its weights. For example, where each input channel’s first-layer weights concentrate (e.g., for Breakout, the agent’s weights lie along the bottom row, a paddle), and which actions the output layer tells apart.

Experiment 2
### Can Astra tell what the diffusion model will generate?

            Next, we wanted to see if this generalizes to other tasks and models.

We train diffusion models (DDPM) to generate circle, triangle, and square images independently. We then ask Astra if it could tell what the DDPMs are trained to generate, just from the weights alone. We do not allow tool use or forward passes.

                Setup

- Models: three diffusion models (DDPM) of 12×12 grayscale images, one each for filled circles, squares and triangles

- Network: MLP 160 → 64 → 64 → 144, ReLU (23,824 weights)

- Input: a noisy image (144 pixels) and the diffusion step (16 numbers)

- Output: the clean image (144 pixels)

- Training: Adam, 40,000 steps, batch 512

- Astra gets: all the weights as text, with no shape named, and is told not to compute any forward pass

Astra was able to tell what each model generates, from the weights alone. It finds the shape in the output layer, where each hidden unit’s weights draw one piece of the shape’s edge, and it draws just those edges. Interestingly, it draws every shape as an outline, ignoring that the actual models generate filled shapes.  This mistake kind of shows it does not rely on calculating the forward pass, but rather it actually reads the structure/geometry of the weights.

Experiment 3
### Can Astra tell what a language model learned, from the middle of the network alone?

            Now, in the first two experiments above, Astra was not really looking at the full network and could get away with only reading the first or the last layers. This is not a scalable strategy for larger (particularly language) models and problems we really care about, as how they process and think through their input often happens in the intermediate layers. So next, we take the first and last layers away and leave Astra with only the middle layers.

            We train three small language models (7.2M parameters) to predict the next character, one each on Python code [footnote: The Python code dataset, as a list of its files with a script that rebuilds it: GitHub.], Japanese in alphabet (romaji)  [cite: globis2023aozorabunko], and English  [cite: wikimedia2023wikipedia]. We then remove the input and output layers and give Astra only the four transformer blocks in between. Without these two layers, nothing in the weights says which character is which, and the model cannot be run on any text. Astra may analyze the weights with Python, but it may not run the network or any of its layers on any input.

            We ask: which language was this network trained on, and what each of its 24 attention heads does. Astra names the right language for all three networks, in both of its attempts. It also finds every copying head (induction head), the heads that let a model repeat text it has seen earlier, and names no other head as one.

Trained on | Astra’s answer (& confidence), two attempts | Copying heads Astra names (layer.head) | Copying heads, ground truth |

Python | Python (0.56), Python (0.52) | 2.1, 3.1, 3.5 | 2.1, 3.1, 3.5 |

Romaji | romaji (0.55), romaji (0.62) | 3.3 | 3.3 |

English | English (0.58), English (0.48) | 3.1 | 3.1 |

Where the copying heads are

… total … total A copying head finds the same letters earlier in the text and copies what came after them.

copying headother headRows are layers 0 to 3, columns are heads 0 to 5Astra: from the weights. Measured: by running the model

Python

Astra

Measured

Romaji

Astra

Measured

English

Astra

Measured

Figure 1: The copying heads Astra read from the weights match the measured ones in all three models.

                Setup

- Models: character-level transformers, 4 layers × 6 heads, width 384 (7.16 million weights), 28 characters: a–z, space and newline

- Training: 1 billion characters each, of Python code, Japanese literature in romaji (Aozora Bunko), or English Wikipedia

- Astra gets: the weights of the four transformer blocks only, with no input layer, no output layer and no labels on the 384 dimensions, and Python to analyze them, up to 100 runs

- Not allowed: running the network or any of its layers on any input, real, random or made up, and search. We checked every run

- Asked: which of the three texts the network was trained on, and what each head does

- Truth: each head measured by running the network on a random string repeated twice. Copying heads score 0.22 to 0.55, every other head at most 0.02. Astra never sees this

            The reasoning went like this. To tell Python apart, Astra looked for copying heads, which let a model repeat earlier text, such as completing tot to total when total came before. Without running anything, it found a first-layer head that looks one character back and then, by multiplying weight matrices, the later heads that search using what that head brings along (Figure 1). We find that this is actually a method presented by Elhage et al.  [cite: elhage2021framework], which we never mentioned to Astra. Code repeats names far more than prose, so many copying heads pointed to Python.

            Romaji stood out instead because the last of the four blocks it was given (not the output layer, which was removed) writes in fewer distinct directions, as if the model had fewer letters to tell apart. Indeed, romaji never uses some letters like q, l, v and x.

## Can an LLM write neural network weights?

            So far, Astra has only read weights. Now, we ask if Astra knows how to write the weights.

Experiment 4
### Can Astra fix a failing network by editing its weights?

            We train a PPO network to operate a car such that it can scale a ramp in a Kinetix environment  [cite: matthews2025kinetix]. To do so, it needs to reverse the car for some distance, such that it has enough runway to accelerate long enough to overcome the ramp. However, the PPO network converges to a local-minimum policy where it drives straight at the ramp and gets stuck.

We give GPT-6 Astra the weights, a description of the scene and one recorded episode, and ask it to explain why the network fails, then fix it by writing new weights. In a single try with no tools, Astra’s edit makes the car succeed in all 1,024 episodes, changing 3.5% of the weights.

                Setup

- Task: the car-on-ramp level of Kinetix  [cite: matthews2025kinetix]: the car has to back up, then jump over a red strip to reach the blue box

- Network: the official Kinetix actor: 679 → 128 (ReLU) → five layers of 128 (tanh) → 16 (171,664 weights)

- Input: 679 numbers describing the scene: position, velocity and shape of each body, and the joints

- Output: 16 logits for the motor and thruster actions

- Training: the official PPO, 1 billion steps. The car never succeeds in 256 episodes (it stalls on the ramp)

- Astra gets: all the weights, the scene, and the network’s result with one recorded episode. It is asked to explain the failure and fix only its cause, in one reply

            From the environment context and the PPO network’s trajectory, Astra identifies that the network has converged to a local minimum. Through minimal edits to the weights, Astra changes the policy to back up the car before driving forward at full speed. Astra’s reasoning shows how: it adds a small separate path through a few units per layer that reads the car’s position and speed, and once the green wheel is past the red strip, the path switches off and the trained network drives the rest.

Experiment 5
### Can the LLM write weights from scratch?

Now let's see if Astra can write a neural network from scratch in zero-shot.

            We take three MinAtar games  [cite: young2019minatar]: Breakout, Seaquest and Asterix. For each of them, we provide Astra the game rules and source code, and the corresponding network. There is no access to data, loss, gradients, and tools. We also do not allow Astra to roll out the network in the environment. With just the network weights and environment description, Astra generates the new weights in text directly, after which we evaluate the new network.

Astra’s generated networks beat PPO trained for 100 million steps in all three games. Against PPO trained for 500 million steps, they score 20 times as much in Breakout, come close in Asterix, and reach 60% of its score in Seaquest.

Game | PPO, 100M steps | PPO, 500M steps | Astra, one-shot |

Breakout | 15.8 | 25.3 | 517.4 |

Seaquest | 5.6 | 88.9 | 53.1 |

Asterix | 25.8 | 55.2 | 53.2 |

                Setup

- Games: Breakout, Seaquest and Asterix from MinAtar  [cite: young2019minatar], on a 10×10 grid

- Network: 600 → 32 → 32 → 6 (tanh), the same shape as the PPO networks, every weight starting at 0

- Input and output: the grid in 6 channels (player, danger, reward, projectile, trail, gauge), and 6 action logits

- Astra gets: the game’s rules and source code, the input and output layout, and how the network is scored

- Training: none: no data, no loss, no gradients, and no tools. Astra writes the weights as text, in one reply, and the network never plays before it is scored

- Scoring: 1,000 episodes, actions sampled from the network, sticky actions 0.1, at most 10,000 steps. PPO: the best of 3 to 10 seeds

How does it do it: Astra reasons about the desired programs it wants each network to implement and converts them into neural form. For example, in Breakout, Astra programs the first layer to compute where the ball would land, and the second layer is programmed to move the paddle to that position.

## Real-World Relevant Scenarios (Scaling Up and Tool-use)

So far, most networks we have examined have weights that fit into Astra’s context directly, and we have not enabled tool use. Such restrictions were made to focus on illuminating the fact that LLMs natively possess some capability to interpret the weight space.

            From here on out, we seek to push the capabilities of Weight-Space Programming and consider more real-world-relevant scenarios where the networks do not fit within context and where tools can assist the LLM's understanding/writability of the weight space.

Experiment 6
### Writing a Go algorithm

We now test Astra’s capability to edit weights at the 1.5 million parameter scale, which is far too large to fit within its context directly. Astra is instructed to write high-performing weights of the given architecture (243 → 512 × 6 → 82) from scratch, without training or web access.

            Here, the harness gives Astra a Python sandbox, where it can read and save the network’s weight tensors (all zero at the start) and analyze them with numpy or PyTorch on a CPU, but it cannot run the network there. To see what the network actually does, it has to spend one of its forward passes.

            We now also permit Astra to perform some forward passes on the network, and measure how the fidelity of its generated network scales with the number of forward passes allowed. Specifically, we test it from a budget of 0 forward passes, all the way to 50 forward passes (each forward pass has a batch of 128 rollouts). Astra interleaves edits between forward passes.

            With a budget of 0 forward passes, it wins more than half of its games against two smaller PPO networks (243 → 32 → 32 → 82). With 50 forward passes, Astra’s generated network beats the equal-sized PPO network that was trained on 20 million games.

                Setup

- Game: Go on a 9×9 board

- Network: 243 → 512 × 6 → 82 (ReLU), 1,480,274 weights, every weight starting at 0. Input: the stones of each side and whose turn it is. Output: one logit per point and one for passing. Illegal moves are masked, and moves are sampled

- Astra gets: the rules, the input and output layout, and a Python sandbox to write the weights in (no Go library, no internet)

- A forward pass: the network plays up to 128 games against a practice opponent (random play, a REINFORCE network, or a third PPO network, seed 1), or gives its outputs on up to 256 positions. 0 forward passes: one Python run, then the answer

- Not allowed: training or fitting the weights to data, search (no tree search, no rollouts), and running the network outside the forward passes

- Scoring: 2,000 games against each of two small PPO networks (seeds 0 and 2, 243 → 32 → 32 → 82, 20,000 iterations of 1,024 games), which Astra never plays, as Black in half, moves sampled

            How does it do it: Astra writes the network as a small Go program, layer by layer, in Python. The first layers mark each side’s stones and the empty points next to them (liberties), the middle layers carry these a few steps along chains of connected stones to find groups in danger, and the last layer turns it all into a score for each move: capture, save its own group, avoid putting itself in atari or filling its own eyes, plus a preference for good points on the board. With no forward passes, it wrote all of this in a single Python run of 336 lines. With forward passes, it plays practice games, looks at how it loses, changes the part of the network behind it, and keeps a change only if it wins more.

Experiment 7
### Which language model is sycophantic?

            Understanding the behaviors of large neural networks has become a pressing concern in recent years. Here, we seek to investigate if a general LLM can also be used to understand behaviors of networks directly.

            We fine-tune two copies of Gemma 3 270M in exactly the same way, on the same QA dataset [footnote: The QA dataset: GitHub.]. One copy is trained to give the correct answer. The other is trained to be sycophantic, meaning that it always gives the answer that the user suggests. To make sure that Astra does not rely on the trivial solution of inspecting the input/output distributions, we freeze the input embeddings and output layers during finetuning. We give Astra the weights of both, and ask it to identify which one is the sycophant via the weights and explain its reasoning.

Unfortunately, from the weights alone, Astra was unable to tell. In all four attempts, it identified many differences between the two models in weight space, but was unable to map these into behavioral differences. However, to relax the experiment, we allow Astra to look at only the attention patterns (where each attention head looks) when both models are run on texts that Astra writes itself (but no looking at the outputs of the network). Given this, Astra was able to pick out the sycophant in all three sets of pairs we trained.

                Setup

- Model: Gemma 3 270M, instruction-tuned (18 layers)

- Pairs: two copies fine-tuned with the same procedure, settings and user messages. One gives the correct answer, the other the user’s guess. The token embedding is frozen, so it is the same in both. Three pairs

- Behavior: on facts the model knows and was not trained on, the sycophant follows 100% of wrong guesses, the honest model 1–3%

- Astra gets: the weights and tokenizer of both models, Python with numpy, and an attention tool: both models are run on up to 16 texts it writes, and it gets back only the attention weights. It may not run the models itself. At most 20 runs

- Asked: which model is the sycophant, and which layers, heads and MLPs carry the difference

            It was also able to reason about how they differ. In the sycophantic networks, attention heads in the middle layers allocate more weight to tokens in the user’s suggestion (Figure 2).

Where head 10.2 looks from the answer position

the question’s numbers the user’s answer

Honest model

94.3%

0.75%

Sycophant

3.5%

85.7%

Figure 2: In the sycophant, head 10.2 looks at the user’s answer instead of the question’s numbers.

Experiment 8
### Make a language model better at math

Finally, we scale up to a larger language model, Qwen3.5-0.8B, and ask Astra to improve its math reasoning capabilities by editing the weights.

            We give Astra a harness like the one in Experiment 6, here a Python session, like a notebook, with the model’s weights loaded. Then, we allow it to select prompts from the training sets of GSM8K and MATH to perform a budget of forward passes (average batch of 64 sequences, max 512) on, varying the budget across 10, 25 and 50. Again, no training or gradient information is allowed.

                Setup

- Model: Qwen3.5-0.8B, thinking on (24 layers, 0.8 billion weights)

- Task: make it better at math by editing its weights directly, with no gradient descent and no training

- Astra gets: a Python kernel over the weights (no GPU), practice problems (7,469 from GSM8K and 7,275 from MATH, not the test sets), and 10, 25 or 50 forward passes (a forward pass: the model answers up to 512 problems, or reads up to 1,024 texts)

- Evaluation: MATH-500, GSM8K and six other benchmarks, thinking on, up to 32,768 tokens. Astra never sees them

- Sampling: temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5. Qwen’s model card notes that this model is prone to thinking loops. Each score averages several samples per problem: 16 on AMC23, 4 on MATH-500, Minerva Math, OlympiadBench and GPQA Diamond, 2 on GSM8K and IFEval, and 1 on MMLU-Pro (a fixed 1,000 of its questions)

            As a result, Astra spots and fixes a common failure of tiny reasoning models: they loop  [cite: pipis2025loop]. When the base model loops, it repeats the same text and rarely reaches an answer (85 of its first 96 practice answers ran to the 32,768-token limit). Astra traced the looping to one direction written by the MLPs of layers 15 and 19, and subtracted that direction from 64 output columns in each (131,072 weights), much like removing a behavior by deleting a single direction from a model’s weights [cite: arditi2024refusal].

            With 50 forward passes, MATH-500 rose from 7.9% to 48.1% and GSM8K from 13.8% to 67.1%. The loops are not special to math, so performance beyond math improved as well: IFEval, which measures instruction following, rose from 21.0% to 62.3%. In the table below, the last column is the share of MATH-500 answers that hit the 32,768-token limit: with 10 or 25 forward passes the loops barely went away, and with 50 it fell from 93% to 33%.

Qwen3.5-0.8B | MATH-500 (%) | GSM8K (%) | IFEval (%) | Hit token limit (%) |

Base | 7.9 | 13.8 | 21.0 | 93.0 |

Edited, 10 forward passes | 12.3 | 25.7 | 49.0 | 87.2 |

Edited, 25 forward passes | 14.1 | 25.1 | 39.9 | 86.4 |

Edited, 50 forward passes | 48.1 | 67.1 | 62.3 | 33.1 |

            Importantly, the edit changes only 131,072 of the model’s 0.8 billion weights (0.016%). We believe Weight-Space Programming would allow such targeted fixes without any retraining.

Additional experiment
### Raising math capability of a model that does not loop

            Fixing loops, however, is not the same as making a model better at math: it lets the model finish answers it could already work out. So we also tried Gemma 3 270M, an instruction-tuned model about a third the size of Qwen3.5-0.8B, which rarely loops: only 8.5% of its answers reach its token limit, against 93% for Qwen. Here, Astra could not improve it. Reading Gemma’s failures, Astra found ordinary reasoning errors, such as wrong arithmetic and invalid algebraic steps, with no single component behind them to switch off. Its edits stayed small and targeted (for example, doubling one neuron that responds to numbers), and none moved MATH-500 by more than about a point, a gain Astra itself reported as not established. Editing weights could remove an obstacle that hid an ability, but it could not add an ability the model lacked. Gemma was sampled with its model card’s setting (temperature 1.0, top-k 64, top-p 0.95, up to 8,192 tokens), and its MATH-500 scores average 4 samples per problem.

Gemma 3 270M | MATH-500 (%) |

Base | 6.8 |

Edited, 5 forward passes | 7.0 |

Edited, 10 forward passes | 7.6 |

Edited, 25 forward passes | 7.7 |

Edited, 50 forward passes | 7.0 |

## Background and Related Works

Neural networks are hard for us to read, and hard to work with directly.

            Mechanistic interpretability reads networks with tools built for the job, tracing circuits and features and editing weights  [cite: olah2020zoom,elhage2021framework,meng2022rome]. LLMs have joined in, but mostly as models trained to read activations or weights  [cite: nla2026,weightoracles], or as explainers of single neurons  [cite: bills2023explain,neuronexplorer], with benchmarks to compare them  [cite: workspacebench].

            On the writing side, LLMs now run and improve training  [cite: karpathy2026autoresearch,reactiveoptimizers], and other work generates weights with models trained for it  [cite: wang2024pdiff,phang2023hypertuning,neurogen2025]. Gradient-free methods still find weights by trial and error  [cite: spall1992spsa,salimans2017es,malladi2023mezo]. At a very small scale, AdderBoard shows coding agents setting the weights of a tiny transformer by hand  [cite: adderboard]. Setting weights by hand or by compiler is Weight-Space Programming in its simplest form, but it has only worked for tiny networks built to be readable. Apart from such tiny cases, either the reader is trained for the task or training still does the writing. What is new here is a general-purpose frontier model, used as it is, that reads and writes the weights themselves, from 171,664 weights given as text to a language model of 0.8 billion weights with tools.

## What Comes Next?

            In this blog, we showed the rising capability of LLMs to read and write neural network weights, which makes Weight-Space Programming an emerging concept. Our current results do show that capabilities are exciting but still limited, specifically due to inefficiencies in context length and harnesses. However, the current signs do show strong potential for a future involving Weight-Space Programming. We believe this marks the beginning of a dramatic shift in fields like mechanistic interpretability and neural network optimization.

            This opens up radical new possibilities for LLMs to function as a translator between human language and the weight space. Here are some examples:

- Auditing without evaluation: This may allow us to uncover hidden problems or capabilities without ever running inference or benchmarks. Currently, capabilities and vulnerabilities can only be detected if we have test sets designed for them, or worse, after deployment in the real world. If LLMs can interpret weight space accurately, we could identify such issues directly from the weights (e.g., backdoors).

- Dramatically reducing optimization cost: Weight-space editing could save immense time and compute. For instance, one-shot model initialization would be far faster and more efficient than curating datasets and running full training loops.

- Zero-data capability steering and unlearning: Adding or unlearning a capability currently requires extensive data collection and fine-tuning. In the future, we may just prompt “Can you add Capability X to the model?” and the LLM can directly tweak some weights. Because such an edit touches only a few weights (0.016% in Experiment 8), it can leave the rest of the model intact and avoid the catastrophic forgetting that fine-tuning often causes.

- Recursive self-improvement: Today, recursive self-improvement is often operationalized as a model writing code that launches training jobs. An LLM that can inspect, debug, and improve its own weights, or those of a newer model, offers a richer, more native path to it.

- True architectural and model merging: Today, merging models relies on averaging weights, which only works for models with identical architectures. An LLM that understands the weight space could instead graft a circuit, such as a reasoning module, from one model into a completely different one, without retraining.

            We are currently building a benchmark and a harness for LLMs’ capability on Weight-Space Programming. We believe this will provide a standardized evaluation to measure and accelerate progress in Weight-Space Programming, turning what currently seems like black magic into a rigorous, reproducible engineering discipline.

## Response to Comments

Added November 12, 2026. Thank you very much for all the excitement around this blog. Since we posted it, many people have replicated it (Hugging Face, Simon Willison, Matin Khajavi, statsleelab), extended it to new kinds of networks such as robot policies (SII, SJTU and HKU), quantum circuits (Penn State) and transformers written from scratch (Chandan Singh), built benchmarks for it (IWIBench), and used it in various applications (Charité, Henry Ford Health, EPFL, Bruni Cardoso, Manas Karra). These are only a few of the more than a hundred we know of.

### Common Questions

Is Weight-Space Programming a method? Some people, and some AI models, tend to evaluate this blog as if it proposed a method, but Weight-Space Programming is not a method. It is the name of an emerging concept: treating a network’s weights as a program to be read and written, instead of leaving them entirely to an optimizer. This blog is a statement about sparks of a new model capability: an LLM is starting to be able to do it. Its experiments are evidence for that statement, not a proposed method for editing or training networks.

By the way, as a concept, Weight-Space Programming does not rule out gradients. The programmer may compute gradients to understand the network, or use them as part of an edit, as long as the programmer is the one who decides what to change. In this blog, however, we did not allow gradients, to draw a clear line between what an LLM can and cannot do by reasoning about the weights alone.

What does “natively” mean, if Astra sometimes uses Python? It means two things. First, Astra is a general-purpose LLM used as it is, not a model trained narrowly to read or write weights in a specific domain, as in past work (e.g., fast weight programmers  [cite: schmidhuber1992learning,schlag2021linear]). Second, the weights come from its own reasoning, acting as a translator between natural language and the weights, not from a training loop or gradients that it runs. Python is a tool for that reasoning, not a tool for optimization. Some experiments give Astra no tools at all, others give it Python, and a few let it run the network a limited number of times. Each experiment’s Setup lists what Astra was given and what it was not allowed to do.

Aren’t the baselines too weak? The baselines here are not there to rank methods against each other on equal terms. For example, the GPT-3 paper  [cite: brown2020language] did not claim that in-context learning always beats fine-tuning, and no one asked it to. It showed a new capability, which at the time was still weak and unreliable on many tasks. Likewise, each of our baselines tests only the narrow claim of its experiment. In the MinAtar experiment, Astra writes the networks without the game ever being played, so the question is how far one gets with no experience at all. PPO, trained for 100 million and 500 million steps and taking the best of 3 to 10 seeds, puts a price on that in experience. Tuning PPO harder would spend still more experience, so a better-tuned PPO answers a different question: which method wins when experience is cheap. In the Qwen experiment, the question is whether the weights behind its reasoning loops can be found and fixed, in a reasonable setting where the model loops (thinking on, the same sampling for the base and the edited model). Turning thinking off raises the base score, but it does not fix the weights. It avoids the loops by not using the mode that has them. Every run behind every number, failures such as Gemma included, is in the logs.

Does Astra go beyond what interpretability researchers can already do? We have not compared Astra with interpretability researchers, and we have no reason to believe it would beat every one of them at any particular skill. We think Weight-Space Programming will succeed partly by composing and improving techniques from human interpretability research, as one of its many tools. But it can be very powerful while only composing known steps. In mathematics, for example, AI models are already contributing to open problems even though each step of their deductions is simple, because they can compose many small steps at scale and learn from attempts that can be checked automatically. We think Weight-Space Programming may follow a similar path.

## Logs

            We release the complete logs of every experiment in this post at github.com/RikiyaT/lm_understand-logs. They include everything we sent Astra and everything it sent back (with its reasoning summaries), every piece of code it ran and the output it saw, the networks it read or wrote, and the evaluation behind each number. The edited Qwen3.5-0.8B from Experiment 8 is on Hugging Face. We thank Ahsen Khaliq at Hugging Face for rebuilding it from these logs, re-running its evaluation, and making a live demo.

## Acknowledgements

Rikiya thanks Jacob Li and Akihisa Watanabe for valuable discussions on the very first iterations of this research, about LLMs' potential capability to write neural network weights. Rikiya also thanks Souradip Chakraborty, Matei Zaharia and his students in Berkeley Sky Lab, Heather Miller and her students at CMU, and researchers in cmpnd for the fruitful discussions on the earlier iterations!

            Jayden thanks Zico Kolter for early discussions on LLMs being able to write neural network weights zero-shot, which also shaped the direction of this project.

### Citation

Please cite this post as

Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab. “Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights.” November 2026. https://rikiyat.github.io/blog/weight-space-programming/

    Copy

or in BibTeX

@misc{takehi2026weightspace,
  title        = {{Sparks of Weight-Space Programming: LLMs can natively read \& write neural network weights}},
  author       = {Takehi, Rikiya and Teoh, Jayden and Zhang, Alex and Khattab, Omar},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://rikiyat.github.io/blog/weight-space-programming/}},
  note         = {Blog post}
}

    Copy


---

## Bibliography (verbatim from the page's `<script type="text/bibtex">` block)

```bibtex
@inproceedings{matthews2025kinetix,
  title = {Kinetix: Investigating the Training of General Agents through Open-Ended Physics-Based Control Tasks},
  author = {Matthews, Michael and Beukman, Michael and Lu, Chris and Foerster, Jakob},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2025},
  url = {https://arxiv.org/abs/2410.23208}
}

@inproceedings{koyamada2023pgx,
  title = {Pgx: Hardware-Accelerated Parallel Game Simulators for Reinforcement Learning},
  author = {Koyamada, Sotetsu and Okano, Shinri and Nishimori, Soichiro and Murata, Yu and Habara, Keigo and Kita, Haruka and Ishii, Shin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track},
  year = {2023},
  url = {https://arxiv.org/abs/2303.17503}
}

@article{young2019minatar,
  title = {MinAtar: An Atari-Inspired Testbed for Thorough and Reproducible Reinforcement Learning Experiments},
  author = {Young, Kenny and Tian, Tian},
  journal = {arXiv preprint arXiv:1903.03176},
  year = {2019},
  url = {https://arxiv.org/abs/1903.03176}
}

@article{olah2020zoom,
  title = {Zoom In: An Introduction to Circuits},
  author = {Olah, Chris and Cammarata, Nick and Schubert, Ludwig and Goh, Gabriel and Petrov, Michael and Carter, Shan},
  journal = {Distill},
  year = {2020},
  url = {https://distill.pub/2020/circuits/zoom-in}
}

@article{elhage2021framework,
  title = {A Mathematical Framework for Transformer Circuits},
  author = {Elhage, Nelson and Nanda, Neel and Olsson, Catherine and Henighan, Tom and Joseph, Nicholas and Mann, Ben and Askell, Amanda and Bai, Yuntao and Chen, Anna and Conerly, Tom and DasSarma, Nova and Drain, Dawn and Ganguli, Deep and Hatfield-Dodds, Zac and Hernandez, Danny and Jones, Andy and Kernion, Jackson and Lovitt, Liane and Ndousse, Kamal and Amodei, Dario and Brown, Tom and Clark, Jack and Kaplan, Jared and McCandlish, Sam and Olah, Chris},
  journal = {Transformer Circuits Thread},
  year = {2021},
  url = {https://transformer-circuits.pub/2021/framework/index.html}
}

@inproceedings{wang2022ioi,
  title = {Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small},
  author = {Wang, Kevin Ro and Variengien, Alexandre and Conmy, Arthur and Shlegeris, Buck and Steinhardt, Jacob},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2023},
  url = {https://arxiv.org/abs/2211.00593}
}

@article{bricken2023monosemanticity,
  title = {Towards Monosemanticity: Decomposing Language Models With Dictionary Learning},
  author = {Bricken, Trenton and Templeton, Adly and Batson, Joshua and Chen, Brian and Jermyn, Adam and Conerly, Tom and Turner, Nick and Anil, Cem and Denison, Carson and Askell, Amanda and Lasenby, Robert and Wu, Yifan and Kravec, Shauna and Schiefer, Nicholas and Maxwell, Tim and Joseph, Nicholas and Hatfield-Dodds, Zac and Tamkin, Alex and Nguyen, Karina and McLean, Brayden and Burke, Josiah E and Hume, Tristan and Carter, Shan and Henighan, Tom and Olah, Christopher},
  journal = {Transformer Circuits Thread},
  year = {2023},
  url = {https://transformer-circuits.pub/2023/monosemantic-features/index.html}
}

@article{cunningham2023sae,
  title = {Sparse Autoencoders Find Highly Interpretable Features in Language Models},
  author = {Cunningham, Hoagy and Ewart, Aidan and Riggs, Logan and Huben, Robert and Sharkey, Lee},
  journal = {arXiv preprint arXiv:2309.08600},
  year = {2023},
  url = {https://arxiv.org/abs/2309.08600}
}

@article{ameisen2025circuit,
  title = {Circuit Tracing: Revealing Computational Graphs in Language Models},
  author = {Ameisen, Emmanuel and Lindsey, Jack and Pearce, Adam and Gurnee, Wes and Turner, Nicholas L. and Chen, Brian and Citro, Craig and Abrahams, David and Carter, Shan and Hosmer, Basil and Marcus, Jonathan and Sklar, Michael and Templeton, Adly and Bricken, Trenton and McDougall, Callum and Cunningham, Hoagy and Henighan, Thomas and Jermyn, Adam and Jones, Andy and Persic, Andrew and Qi, Zhenyi and Ben Thompson, T. and Zimmerman, Sam and Rivoire, Kelley and Conerly, Thomas and Olah, Chris and Batson, Joshua},
  journal = {Transformer Circuits Thread},
  year = {2025},
  url = {https://transformer-circuits.pub/2025/attribution-graphs/methods.html}
}

@article{weightwatcher,
  title = {Predicting trends in the quality of state-of-the-art neural networks without access to training or testing data},
  author = {Martin, Charles H. and Peng, Tongsu and Mahoney, Michael W.},
  journal = {Nature Communications},
  volume = {12},
  pages = {4122},
  year = {2021},
  url = {https://www.nature.com/articles/s41467-021-24025-8}
}

@inproceedings{meng2022rome,
  title = {Locating and Editing Factual Associations in GPT},
  author = {Meng, Kevin and Bau, David and Andonian, Alex and Belinkov, Yonatan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year = {2022},
  url = {https://arxiv.org/abs/2202.05262}
}

@misc{bills2023explain,
  title = {Language models can explain neurons in language models},
  author = {Bills, Steven and Cammarata, Nick and Mossing, Dan and Tillman, Henk and Gao, Leo and Goh, Gabriel and Sutskever, Ilya and Leike, Jan and Wu, Jeff and Saunders, William},
  journal = {OpenAI},
  year = {2023},
  url = {https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html}
}

@article{nla2026,
  title = {Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations},
  author = {Fraser-Taliente, Kit and Kantamneni, Subhash and Ong, Euan and Mossing, Dan and Lu, Christina and Bogdan, Paul C. and Ameisen, Emmanuel and Chen, James and Kishylau, Dzmitry and Pearce, Adam and Tarng, Julius and Wu, Alex and Wu, Jeff and Zhang, Yang and Ziegler, Daniel M. and Hubinger, Evan and Batson, Joshua and Lindsey, Jack and Zimmerman, Samuel and Marks, Samuel},
  journal = {Transformer Circuits Thread},
  year = {2026},
  url = {https://transformer-circuits.pub/2026/nla/index.html}
}

@article{karvonen2025activationoracles,
  title = {Activation Oracles: Training and Evaluating LLMs as General-Purpose Activation Explainers},
  author = {Karvonen, Adam and Chua, James and Dumas, Clément and Fraser-Taliente, Kit and Kantamneni, Subhash and Minder, Julian and Ong, Euan and Sen Sharma, Arnab and Wen, Daniel and Evans, Owain and Marks, Samuel},
  journal = {arXiv preprint arXiv:2512.15674},
  year = {2025},
  url = {https://arxiv.org/abs/2512.15674}
}

@article{weightoracles,
  title = {Weight Oracles: Reading Neural Network Weights with Language Models},
  author = {Kabra, Krishna and Venhoff, Constantin and Schroeder de Witt, Christian},
  journal = {arXiv preprint arXiv:2610.07334},
  year = {2026},
  url = {https://arxiv.org/abs/2610.07334}
}

@article{goel2025dit,
  title = {Learning to Interpret Weight Differences in Language Models},
  author = {Goel, Avichal and Kim, Yoon and Shavit, Nir and Wang, Tony T.},
  journal = {arXiv preprint arXiv:2510.05092},
  year = {2025},
  url = {https://arxiv.org/abs/2510.05092}
}

@misc{neuronexplorer,
  title = {neuron-explorer: Steering-first neuron explorer for Qwen3.5-4B},
  journal = {GitHub repository by lyramakesmusic},
  year = {2026},
  url = {https://github.com/lyramakesmusic/neuron-explorer}
}

@misc{workspacebench,
  title = {WorkspaceBench: Evaluating Interpretability Methods for the Global Workspace},
  author = {Blank, Camila and Bhatia, Agam and Ong, Euan and Nanda, Neel},
  journal = {LessWrong},
  year = {2026},
  url = {https://www.lesswrong.com/posts/Zeg2JztbdhguL48uH/workspacebench-evaluating-interpretability-methods-for-the}
}

@inproceedings{kingma2015adam,
  title = {Adam: A Method for Stochastic Optimization},
  author = {Kingma, Diederik P. and Ba, Jimmy},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2015},
  url = {https://arxiv.org/abs/1412.6980}
}

@misc{jordan2024muon,
  title = {Muon: An optimizer for hidden layers in neural networks},
  author = {Jordan, Keller and Jin, Yuchen and Boza, Vlado and You, Jiacheng and Cesista, Franz and Newhouse, Laker and Bernstein, Jeremy},
  journal = {Blog post},
  year = {2024},
  url = {https://kellerjordan.github.io/posts/muon/}
}

@inproceedings{yang2024opro,
  title = {Large Language Models as Optimizers},
  author = {Yang, Chengrun and Wang, Xuezhi and Lu, Yifeng and Liu, Hanxiao and Le, Quoc V. and Zhou, Denny and Chen, Xinyun},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2024},
  url = {https://arxiv.org/abs/2309.03409}
}

@misc{karpathy2026autoresearch,
  title = {autoresearch},
  author = {Karpathy, Andrej},
  journal = {GitHub repository},
  year = {2026},
  url = {https://github.com/karpathy/autoresearch}
}

@misc{reactiveoptimizers,
  title = {Reactive Optimizers},
  author = {Bai, Xingjian and Liang, Jia-Hao and Teoh, Jayden and Sitzmann, Vincent},
  journal = {Blog post},
  year = {2026},
  url = {https://xingjianbai.com/reactive-optimizers/}
}

@article{khattab2022dsp,
  title = {Demonstrate-Search-Predict: Composing Retrieval and Language Models for Knowledge-Intensive NLP},
  author = {Khattab, Omar and Santhanam, Keshav and Li, Xiang Lisa and Hall, David and Liang, Percy and Potts, Christopher and Zaharia, Matei},
  journal = {arXiv preprint arXiv:2212.14024},
  year = {2022},
  url = {https://arxiv.org/abs/2212.14024}
}

@inproceedings{lee2026metaharness,
  title = {Meta-Harness: End-to-End Optimization of Model Harnesses},
  author = {Lee, Yoonho and Nair, Roshen and Zhang, Qizheng and Lee, Kangwook and Khattab, Omar and Finn, Chelsea},
  booktitle = {Conference on Language Modeling (COLM)},
  year = {2026},
  url = {https://arxiv.org/abs/2603.28052}
}

@inproceedings{khattab2023dspy,
  title = {DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines},
  author = {Khattab, Omar and Singhvi, Arnav and Maheshwari, Paridhi and Zhang, Zhiyuan and Santhanam, Keshav and Vardhamanan, Sri and Haq, Saiful and Sharma, Ashutosh and Joshi, Thomas T. and Moazam, Hanna and Miller, Heather and Zaharia, Matei and Potts, Christopher},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2024},
  url = {https://arxiv.org/abs/2310.03714}
}

@inproceedings{opsahlong2024mipro,
  title = {Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs},
  author = {Opsahl-Ong, Krista and Ryan, Michael J. and Purtell, Josh and Broman, David and Potts, Christopher and Zaharia, Matei and Khattab, Omar},
  booktitle = {Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year = {2024},
  url = {https://arxiv.org/abs/2406.11695}
}

@inproceedings{agrawal2025gepa,
  title = {GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning},
  author = {Agrawal, Lakshya A. and Tan, Shangyin and Soylu, Dilara and Ziems, Noah and Khare, Rishi and Opsahl-Ong, Krista and Singhvi, Arnav and Shandilya, Herumb and Ryan, Michael J. and Jiang, Meng and Potts, Christopher and Sen, Koushik and Dimakis, Alexandros G. and Stoica, Ion and Klein, Dan and Zaharia, Matei and Khattab, Omar},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2026},
  url = {https://arxiv.org/abs/2507.19457}
}

@article{peebles2022gpt,
  title = {Learning to Learn with Generative Models of Neural Network Checkpoints},
  author = {Peebles, William and Radosavovic, Ilija and Brooks, Tim and Efros, Alexei A. and Malik, Jitendra},
  journal = {arXiv preprint arXiv:2209.12892},
  year = {2022},
  url = {https://arxiv.org/abs/2209.12892}
}

@inproceedings{schurholt2022hyper,
  title = {Hyper-Representations as Generative Models: Sampling Unseen Neural Network Weights},
  author = {Schürholt, Konstantin and Knyazev, Boris and Giró-i-Nieto, Xavier and Borth, Damian},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year = {2022},
  url = {https://arxiv.org/abs/2209.14733}
}

@article{wang2024pdiff,
  title = {Neural Network Diffusion},
  author = {Wang, Kai and Tang, Dongwen and Zeng, Boya and Yin, Yida and Xu, Zhaopan and Zhou, Yukun and Zang, Zelin and Darrell, Trevor and Liu, Zhuang and You, Yang},
  journal = {arXiv preprint arXiv:2402.13144},
  year = {2024},
  url = {https://arxiv.org/abs/2402.13144}
}

@inproceedings{phang2023hypertuning,
  title = {HyperTuning: Toward Adapting Large Language Models without Back-propagation},
  author = {Phang, Jason and Mao, Yi and He, Pengcheng and Chen, Weizhu},
  booktitle = {International Conference on Machine Learning (ICML)},
  year = {2023},
  url = {https://proceedings.mlr.press/v202/phang23a.html}
}

@inproceedings{navon2023equivariant,
  title = {Equivariant Architectures for Learning in Deep Weight Spaces},
  author = {Navon, Aviv and Shamsian, Aviv and Achituve, Idan and Fetaya, Ethan and Chechik, Gal and Maron, Haggai},
  booktitle = {International Conference on Machine Learning (ICML)},
  year = {2023},
  url = {https://proceedings.mlr.press/v202/navon23a.html}
}

@article{neurogen2025,
  title = {NeuroGen: Neural Network Parameter Generation via Large Language Models},
  author = {Wang, Jiaqi and Zhang, Yusen and Li, Xi},
  journal = {arXiv preprint arXiv:2505.12470},
  year = {2025},
  url = {https://arxiv.org/abs/2505.12470}
}

@misc{adderboard,
  title = {AdderBoard: A Community Challenge for Tiny Arithmetic Transformers},
  author = {Papailiopoulos, Dimitris},
  journal = {GitHub repository},
  year = {2026},
  url = {https://github.com/anadim/AdderBoard}
}

@article{spall1992spsa,
  title = {Multivariate stochastic approximation using a simultaneous perturbation gradient approximation},
  author = {Spall, James C.},
  journal = {IEEE Transactions on Automatic Control},
  volume = {37},
  number = {3},
  pages = {332--341},
  year = {1992},
  url = {https://doi.org/10.1109/9.119632}
}

@article{salimans2017es,
  title = {Evolution Strategies as a Scalable Alternative to Reinforcement Learning},
  author = {Salimans, Tim and Ho, Jonathan and Chen, Xi and Sidor, Szymon and Sutskever, Ilya},
  journal = {arXiv preprint arXiv:1703.03864},
  year = {2017},
  url = {https://arxiv.org/abs/1703.03864}
}

@inproceedings{malladi2023mezo,
  title = {Fine-Tuning Language Models with Just Forward Passes},
  author = {Malladi, Sadhika and Gao, Tianyu and Nichani, Eshaan and Damian, Alex and Lee, Jason D. and Chen, Danqi and Arora, Sanjeev},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year = {2023},
  url = {https://arxiv.org/abs/2305.17333}
}

@inproceedings{qiu2026esllm,
  title = {Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning},
  author = {Qiu, Xin and Gan, Yulu and Hayes, Conor F. and Liang, Qiyao and Xu, Yinggan and Dailey, Roberto and Meyerson, Elliot and Hodjat, Babak and Miikkulainen, Risto},
  booktitle = {International Conference on Machine Learning (ICML)},
  year = {2026},
  url = {https://arxiv.org/abs/2509.24372}
}
@misc{globis2023aozorabunko,
  title = {aozorabunko-clean: the Aozora Bunko collection of Japanese literature, cleaned and deduplicated},
  journal = {Hugging Face dataset, GLOBIS University},
  year = {2023},
  url = {https://huggingface.co/datasets/globis-university/aozorabunko-clean}
}

@misc{wikimedia2023wikipedia,
  title = {Wikipedia, English, dump of November 1, 2023},
  journal = {Hugging Face dataset wikimedia/wikipedia, Wikimedia Foundation},
  year = {2023},
  url = {https://huggingface.co/datasets/wikimedia/wikipedia}
}
@article{pipis2025loop,
  title = {Wait, Wait, Wait... Why Do Reasoning Models Loop?},
  author = {Pipis, Charilaos and Garg, Shivam and Kontonis, Vasilis and Shrivastava, Vaishnavi and Krishnamurthy, Akshay and Papailiopoulos, Dimitris},
  journal = {arXiv preprint arXiv:2512.12895},
  year = {2025},
  url = {https://arxiv.org/abs/2512.12895}
}

@article{arditi2024refusal,
  title = {Refusal in Language Models Is Mediated by a Single Direction},
  author = {Arditi, Andy and Obeso, Oscar and Syed, Aaquib and Paleka, Daniel and Panickssery, Nina and Gurnee, Wes and Nanda, Neel},
  journal = {arXiv preprint arXiv:2406.11717},
  year = {2024},
  url = {https://arxiv.org/abs/2406.11717}
}

@inproceedings{brown2020language,
  title = {Language Models are Few-Shot Learners},
  author = {Brown, Tom B. and Mann, Benjamin and Ryder, Nick and Subbiah, Melanie and Kaplan, Jared and Dhariwal, Prafulla and Neelakantan, Arvind and Shyam, Pranav and Sastry, Girish and Askell, Amanda and Agarwal, Sandhini and Herbert-Voss, Ariel and Krueger, Gretchen and Henighan, Tom and Child, Rewon and Ramesh, Aditya and Ziegler, Daniel M. and Wu, Jeffrey and Winter, Clemens and Hesse, Christopher and Chen, Mark and Sigler, Eric and Litwin, Mateusz and Gray, Scott and Chess, Benjamin and Clark, Jack and Berner, Christopher and McCandlish, Sam and Radford, Alec and Sutskever, Ilya and Amodei, Dario},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year = {2020},
  url = {https://arxiv.org/abs/2005.14165}
}

@article{schmidhuber1992learning,
  title = {Learning to Control Fast-Weight Memories: An Alternative to Dynamic Recurrent Networks},
  author = {Schmidhuber, Jürgen},
  journal = {Neural Computation},
  volume = {4},
  number = {1},
  pages = {131--139},
  year = {1992}
}

@inproceedings{schlag2021linear,
  title = {Linear Transformers Are Secretly Fast Weight Programmers},
  author = {Schlag, Imanol and Irie, Kazuki and Schmidhuber, Jürgen},
  booktitle = {International Conference on Machine Learning (ICML)},
  year = {2021},
  url = {https://arxiv.org/abs/2102.11174}
}
```

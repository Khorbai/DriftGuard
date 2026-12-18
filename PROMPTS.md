# Prompts and human contributions
Author: Bailey Khor

AI assistant Claude polished the code in this repository through code review and conversation. In addition, 
Claude and a search engine help share knowledge on the latest developments in concept drift.

## 1. Problem and first design
- Project goal (from my proposal): new ideas on concept drift: change how a model is
  monitored so it does not need retraining all the time. The Elliptic Bitcoin dataset was
  required because I proposed it for the first draft.
- My first plan used a sliding window and a Q-learning agent to decide when to retrain. I
  later decided to drop Q-learning because it was ineffective and decided to focus on tree-based 
  check instead, and it was simpler to explain and worked better.
- Core idea I kept: each tree of a Random Forest is a learned pattern; retrain only when most
  patterns stop working.


## 2. Labels and no labels
- "Can't we work on unsupervised / no labels?" -> "Let's try tree agreement."
- "I want the model to handle different datasets ... keep both labelled and unlabelled as an
  option. Perhaps given a dataset it determines if it's labelled or not."
- "If it is labelled, we can check each tree's F1 score. Without labels, look at how the trees
  relate." -> this became the auto mode, a mix of labeled and unlabeled if necessary.

## 3. Statistical limits instead of fixed numbers
- "Wouldn't it be good to use standard deviation instead of the number 3?" / "What would be a
  good statistic to set the limits?" -> I chose a Wilson 95% confidence interval to decide if a batch
  has enough labelled evidence.
- I decided to use a Shewhart control chart (mean - 3 std) as the default, keeping the fixed
  limits only as an option.
- "We should have two checks to control sudden and gradual drift" -> I decided on the EWMA chart for
  gradual drift and asked to draw the EWMA line in the app.
- Number of trees: I let Claude design what is a good tree number for 4 of the dataset. Then realized 
  that 50 trees was not enough. So I suggest scaling with batch size, features, or rows,
  and settled on a minimum of 50 trees, but statistically proportional to the number of
  features when there are many.

## 4. Datasets (my search and choices)
- I proposed and rejected several datasets after checking them (Elliptic2, IBM AMLSim,
  CLEAR-SRAG, M4, UCR/UEA archives, BasicMotions) because they were not tabular streams with
  labels over time.
- I chose Bank Account Fraud (NeurIPS 2022), Electricity, and a recent cyber-attack
  dataset, ACI-IoT-2023, which I found on the CIC website, downloaded and combined
  (`combine_csv.py`, after the files could not be loaded one by one).

## 5. Debugging and tuning that I drove
- Bank Account Fraud F1 = 0.00: fraud is ~1%, so every tree "failed" the fixed 0.5 rule.
  Fix: compare each tree with its own out-of-bag F1 (relative rule) and tune the decision
  threshold -> 0.156, then 0.184 after encoding the text columns.
- Hours with no attacks scored F1 = 0 on ACI-IoT and coloured the heatmap red; I pointed
  this out and they are now left out (NaN/blank).
- Wrong default class on ACI-IoT (the rarest attack type was picked): changed to
  "anything except benign".
- Day/month date confusion in the IoT timestamps: fixed by choosing the reading with the
  smaller time span.
- Electricity under-retraining: I noticed DriftGuard retrained only 5 times while retraining 
  every batch was clearly better. Cause: a 0.5 pass mark is below the F1 of simply guessing a 
  class that is 42% of the data. I asked whether a new rule would be overfitting, asked for it 
  to be tested on all datasets, compared both, argued for keeping it and decided to keep max(0.5, 2p/(1+p)), 
  while reporting its cost on ACI-IoT (it retrains after every batch there) as a limitation.


## Tools
- AI assistant: Claude (Anthropic), used through claude.ai.
- Google search for information and research papers.
- Libraries: scikit-learn, numpy, pandas, Streamlit, Plotly, matplotlib.
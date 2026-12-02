# Post-hoc check of the number of predictions

With three unseen references, each bank increased recall for one class and decreased it for the other. This raises a narrower question. Do the prompts simply admit different numbers of candidates above the fixed confidence threshold?

On the saved HyperACE three-shot predictions only, keep the same number of masks for the two prompts in each tile, bank and seed. Set K to the smaller of their two output counts and keep the K highest-confidence masks for each prompt (original output order breaks ties). Repeat the original matching against both ground-truth types. Keep K=0 cases in the denominators and report how often that happens. Also report each bank's original output counts and the paired recall differences before and after truncation. No model or threshold changes are made. Since K depends on both predictions, this is a diagnostic of selection among the saved candidates and cannot serve as a deployment score.

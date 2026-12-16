# What should be allowed to change about coffee?

A sequence of café orders can make the next order more predictable. The same observations may tell you almost nothing about how coffee grows. There are three distinct decisions here.

1. What does the string mean in this passage?
2. What comes next?
3. Which permanent fact, if any, should be rewritten?

## Why a predictor could change a word it never reads

[Press and Wolf (2017), §3](https://aclanthology.org/E17-2025.pdf) work out the two gradients in a language model. The input lookup routes an update to the IDs read in the context. The full output softmax involves all candidates. If the score of word w is the dot product of its embedding e with a feature vector h, plus a bias, the output contribution to the loss gradient is

    dL / de[w] = (p[w] - 1{target == w}) h

For an absent word it is p[w] h. Predicting a word less often can lower the loss, even when the passage supplies no new definition. If the two tables share their weights, the next lookup also sees that change. This is a training effect. Ordinary inference with fixed weights does not write any rows.

There is a reason to share. The classifier can be a valuable source of information about a word’s behavior. [Papadimitriou and Prince (2025, preprint)](https://arxiv.org/abs/2510.07613) observed semantic and syntactic structure forming early in the vocabulary embeddings of Pythia-12B and OLMo-7B. Losing one readout does not establish a net loss of knowledge.

## Four approaches to maintaining a reusable word

- **Preserve a base.** [Zhang, Wu and Dou (2019), §2.1](https://aclanthology.org/P19-1322.pdf) freeze the pretrained embedding and learn a correction. They penalize the sum of the lengths of those corrections to concentrate changes on fewer words. Their experiments use supervised tasks. [Welch, Mihalcea and Kummerfeld (2020)](https://aclanthology.org/2020.emnlp-main.696/) directly study low-compute language models with frozen, in-domain input embeddings and a separate readout.
- **Separate senses from their use.** [Hewitt et al. (2023)](https://aclanthology.org/2023.acl-long.506/) learn several context-independent vectors per vocabulary item. Their Backpack model chooses a context-dependent combination. The vectors can still be learned by next-token training. Being independent of the current context and being protected from future updates are different properties.
- **Require a word to explain itself.** [Bosc and Vincent (2018)](https://aclanthology.org/D18-1181/) encode dictionary definitions, reconstruct them and encourage consistency between the vectors read as components and written as headwords. Our C initializer uses a single pass over random component IDs. Their recursive consistency criterion would be an interesting extension.
- **Predict attributes as another task.** [Yuhui Zhang et al. (2020), Table 1](https://aclanthology.org/2020.repl4nlp-1.21.pdf) use HowNet meaning components, called sememes. On their Chinese language modeling task the baseline perplexity was 49.01, the extra prediction task alone gave 49.14, feeding in the semantic features gave 47.37 and combining both gave 46.53. They predict components of the next token from context. Here we ask the current word's own row to answer dictionary questions without context.

## What counts as evidence?

[Kabbach, Gulordava and Herbelot (2019)](https://aclanthology.org/P19-2022.pdf) adapt word learning rates based on how informative the context appears. They address acquiring a new word under incremental training. [Rodd (2026)](https://doi.org/10.1016/j.tics.2026.05.003) proposes a cognitive account combining stable lexical knowledge, expectations in the present situation and associations retrieved from episodes. It is a proposal about human interpretation, not a software benchmark.

Our proposed write rule starts with a **particular disputed field**, such as a café’s default. Let H be the hypothesis that the default has changed, E a new observation, and C everything already known about the episode. The evidence in bits for this change is

    log2 P(E | H, C) - log2 P(E | unchanged default, C)

This is quite different from how many bits the next token costs to predict. A bizarre order may be equally unlikely under both menus and contribute zero evidence. An explicit correction from a reliable source could outweigh a hundred orders from one visiting tour group. The denominator must allow temporary explanations and the conditioning must account for shared causes. Otherwise the learner treats copies as independent confirmations.

One approach to unknown boundaries is [Adams and MacKay (2007)](https://arxiv.org/abs/0710.3742), who track a posterior over how long the current regime has lasted. Our [café test](gate/) uses a much simpler rule with known day boundaries. Its eight-day failure case shows why independence matters. None of these experiments automatically infers the owner of an arbitrary English assertion.

"""Natural language autoencoder (NLA) experiments on the autoformalizers' pre-generation states (see NLA_plan.md).

The released Qwen2.5-7B-Instruct NLA (kitft/nla-qwen2.5-7b-L20-{av,ar}) reads the residual stream at the output of
block 20, which is ``hidden_states[21]`` in HF indexing and layer 21 in our activation stores (layer 0 = embeddings).
Kimina-Autoformalizer-7B and StepFun-Formalizer-7B share its architecture (28 x 3584).
"""
NLA_LAYER = 20          # block index (NLA convention)
STORE_LAYER = 21        # the same state in our stores (HF hidden_states index)
NLA_MODELS = ("kimina", "stepfun")
AV_REPO = "kitft/nla-qwen2.5-7b-L20-av"
AR_REPO = "kitft/nla-qwen2.5-7b-L20-ar"

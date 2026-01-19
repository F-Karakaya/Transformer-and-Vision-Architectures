# The Attention Mechanism

## What is Self-Attention?

Self-Attention is the core mechanism that distinguishes Transformers from previous sequence models. It allows the model to weigh the importance of different elements in the input sequence (or image patches) when processing a specific element.

## The Mathematical Formulation

Attention is described as a query functional mapping. For each token, we compute a **Query ($Q$)**, a **Key ($K$)**, and a **Value ($V$)**.

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

### Step-by-Step Breakdown

1.  **Linear Projections**:
    The input vector $x$ is projected into three distinct vectors using learnable weight matrices:
    - $q = x W_Q$ (What I am looking for)
    - $k = x W_K$ (What I contain)
    - $v = x W_V$ (What I will pass on)

2.  **Scaled Dot-Product Attention**:
    - We compute the dot product between the Query of the current token and the Keys of all other tokens. A high dot product indicates high relevance (similarity).
    - We divide by $\sqrt{d_k}$ to prevent gradients from vanishing/exploding (Scaling).
    - We apply a **Softmax** function to normalize these scores into probabilities (Attention Weights).

3.  **Weighted Sum**:
    - The output is the weighted sum of the Value vectors, using the attention weights.

## Multi-Head Attention (MSA)

Instead of performing a single attention function, we project queries, keys, and values $h$ times with different, learned linear projections. This allows the model to "attend" to information from different representation subspaces at different positions.

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O
$$

## Vision Context

In ViT:
- **Tokens** are flattened image patches ($16 \times 16$ pixels).
- **Position Embeddings** are added to these tokens to retain spatial information.
- The **CLS Token** interacts with all patch tokens via attention layers to aggregate global image information for classification.

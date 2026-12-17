# Offline A/B Evaluation Report: Accuracy, Precision, Recall, F1 & Latency

**Fine-Tuned Inference Mode:** `./merged_model (4-bit NF4 merged)`

## 1. Validation Token-Level Metrics (`val.jsonl` — Assistant Tokens Only)

| Metric | Base (`Qwen2.5-1.5B-Instruct`) | Fine-Tuned Tutor | Delta |
| :--- | :---: | :---: | :---: |
| **Validation Loss** | 1.7961 | **1.4535** | `-0.3426` |
| **Validation Perplexity** | 6.03 | **4.28** | `-29.0%` |
| **Top-1 Next-Token Accuracy** | 62.87% | **67.77%** | `+4.90 pp` |
| **Top-5 Next-Token Accuracy** | 82.57% | **84.95%** | `+2.38 pp` |
| **Macro Token Precision** | 45.75% | **47.91%** | `+2.16 pp` |
| **Macro Token Recall** | 45.77% | **48.20%** | `+2.43 pp` |
| **Macro Token F1** | 44.17% | **46.64%** | `+2.47 pp` |

## 2. 9-Prompt Subject Tutor Rubric Benchmark (3 per Mode)

| Metric | Base Model | Fine-Tuned Tutor | Delta |
| :--- | :---: | :---: | :---: |
| **Concept Precision** | 100.0% | **100.0%** | `+0.0 pp` |
| **Concept Recall** | 70.9% | **64.8%** | `-6.1 pp` |
| **Concept F1-Score** | 80.7% | **74.7%** | `-6.0 pp` |
| **Tutor Structure Accuracy** | 88.9% | **100.0%** | `+11.1 pp` |
| **Avg Response Latency (s)** | 30.87s | **15.91s** | `-14.96s` |
| **Throughput (tokens/s)** | 10.38 | **10.89** | `+0.51` |

## 3. Side-by-Side Generation Samples

### [Explain Concept] `Explain the concept: Artificial Neuron (Perceptron)`
- **Base:** P=1.00, R=1.00, F1=1.00, 29.7s (320 tok)
- **Fine-Tuned:** P=1.00, R=1.00, F1=1.00, 7.46s (82 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
An artificial neuron or perceptron is a fundamental building block in neural networks used for processing information. It's designed to mimic the behavior of biological neurons by performing linear combinations on inputs followed by applying an activation function.

### Basic Concept

1. **Input Layer**: The input layer receives data as vectors.
2. **Weighted Sum**: Each input vector has associated weights that determine its contribution to the output. These weights represent how strongly each feature influences the decision-making process.
3. **Bias Term**: A bias term adds a constant value to the weighted sum before passing it through the activation function.
4. **Activation Function**: This non-linear transformation converts the weighted sum into either 0 or 1 based on some threshold. Common choices include the Sigmoid, Hyperbolic Tangent (tanh), Rectified Linear Unit (ReLU), etc., which help in creating different types of decisions like binary classification.

### Mathematical Representation

Let \( x_1, x_2, ..., x_n \) be the n-dimensional input vector with corresponding weight coefficients \( w_1, w_2, ..., w_m \). Let \( b \) be the bias term. Then, the net input (or pre-activation) can be represented as:

\[ z = \sum_{i=1}^{m} w_i x_i + b \]

The activation function typically applied here could be the sigmoid function defined as:

\[ h(z) = \frac{1}{1 + e^{-z}} \]

This function maps any real-valued number to values between 0 and 1

**Fine-Tuned Tutor:**
### Concept of Perceptrons

**Definition:** A single-layer neural network with a linear activation function.

**Components:**
- **Input Layer:** $n$ neurons.
- **Bias Term ($\beta_0$):** Adds bias to input layer.
- **Output Layer:** Single neuron or sigmoid output for classification/regression tasks.

**Activation Function:** Linear $\sigma(x)=x$.

</details>

### [Explain Concept] `Explain the concept: Self-Attention Mechanism`
- **Base:** P=1.00, R=0.80, F1=0.89, 30.33s (320 tok)
- **Fine-Tuned:** P=1.00, R=1.00, F1=1.00, 20.87s (215 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
The self-attention mechanism is a key component in transformer-based models for natural language processing (NLP) tasks such as machine translation, question answering, and text summarization. It allows these models to capture long-range dependencies between elements within sequences of data.

### Conceptual Understanding

In traditional neural network architectures like recurrent neural networks (RNNs), each element in a sequence depends on all previous elements. This can lead to poor performance when dealing with longer sequences because information from distant parts of the input may not be relevant or useful.

Self-attention addresses this issue by allowing different positions in a sequence to attend to other positions based on their relative importance. The attention weights determine how much influence each position has over others during computation.

### How it Works

1. **Input Representation**: Each token in the sequence is represented as a vector.
2. **Dot Product Attention**:
   - For each pair of vectors \( \mathbf{v}_i \) and \( \mathbf{v}_j \), compute the dot product \( \text{dot}( \mathbf{v}_i , \mathbf{v}_j ) = \sum_{k} v_i[k] v_j[k] \).
   - Normalize both vectors so that they have unit length before computing the dot product.
3. **Scaling**: Divide the result by the number of dimensions to avoid numerical issues.
4. **Summation Over All Vectors**: Sum up the normalized dot products across all possible pairs of vectors.
5. **Normalization**: Scale the sum back down using some function (e

**Fine-Tuned Tutor:**
### Self-Attention Mechanism

**Definition:** A self-attention mechanism is a neural network layer that allows each element in a sequence to attend (or "look at") other elements within the same sequence.

**Core Idea:** Each input vector $v_i$ attends to all previous vectors $\{v_1, v_2, ..., v_{i-1}\}$ through dot products with their embeddings $e_j$, then combines these weighted sums using softmax weights over time steps.

**Formalization:** For every position $t \in [0..T]$: $$\textbf{Q}_t = W_q h_t$$ $$\textbf{K}_t = W_k h_t$$ $$\textbf{V}_t = W_v h_t$$ $$a_t = \frac{\textbf{Q}^T \cdot \textbf{K}}{\sqrt{d_k}} + \epsilon$$ where $\epsilon > 0$ prevents division by zero; $h_t$ denotes embedding lookup for token $t$.

</details>

### [Explain Concept] `Explain the concept: GELU Activation Function`
- **Base:** P=1.00, R=1.00, F1=1.00, 29.16s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.67, F1=0.80, 12.23s (135 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
The GELU (Gaussian Error Linear Unit) activation function is a mathematical formula used in neural networks to introduce non-linearity into the model's output. It was introduced by Google as part of their TensorFlow library.

### How it works:

1. **Definition**:
   The GELU equation can be written as:
   \[ \text{gelu}(x) = 0.5 x(1 + \tanh(\sqrt{\frac{2}{\pi}} \cdot x)) \]

2. **Mathematical Formulation**:
   - \( x \): This represents the input value.
   - \( \tanh(x) \): The hyperbolic tangent of \( x \).
   - \( \sqrt{\frac{2}{\pi}} \cdot x \): A scaling factor that helps with numerical stability during computation.
   
3. **Non-Linearity**:
   Unlike ReLU or Sigmoid functions which produce binary outputs (either zero or one), GELU produces values between zero and infinity. This makes it more suitable for tasks where you need continuous predictions rather than discrete ones.

4. **Activation Function Properties**:
   - **Smooth**: GELU has fewer discontinuities compared to other activation functions like ReLU, making it easier on the training process.
   - **Slope at Zero**: At \( x = 0 \), GELU behaves linearly, meaning its derivative equals itself up until \( x = 0 \).

### Why Use GELU?

- **Better Performance**: In many cases

**Fine-Tuned Tutor:**
### **GELU (Guassian Error Linear Unit)**
**Formula:** $f(x)=\frac{x}{1+\exp(-x)}$
- **Pros:** Non-linear activation function that avoids exploding gradients.
- **Cons:** Slightly less expressive than ReLU or Swish due to its non-linearity.

---

### **Swish Activation Function**
**Formula:** $\sigma(\alpha x)$ where $\sigma$ is sigmoid ($\tanh^{-1}$).
- **Advantages:** Faster convergence with similar performance as ReLU but better at handling negative inputs.
- **Disadvantage:** Less interpretable compared to linear activations like ReLU.

</details>

### [Answer Question] `Answer the question: What is the difference between L1 and L2 regularization in terms of geometry, sparsity, and optimization?`
- **Base:** P=1.00, R=0.75, F1=0.86, 32.12s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.25, F1=0.40, 9.14s (94 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
L1 (Least Absolute Shrinkage and Selection Operator) and L2 (Ridge Regression) regularizations both aim to prevent overfitting by adding a penalty term to the loss function during training. However, they differ significantly in their geometric properties, sparsity characteristics, and how they affect model complexity.

### Geometry

- **L1 Regularization**: This method adds a penalty equal to the absolute value of each coefficient multiplied by lambda. The resulting coefficients can be either zero or non-zero but tend towards zeros more frequently than not.
  
  - Geometrically, this means that after applying L1 regularization, many features will have weights set exactly to zero because the sum of all feature weights becomes very small due to the large penalties for having any weight at all. Essentially, it encourages sparse solutions where only some features contribute meaningfully to predictions.

- **L2 Regularization**: In contrast, L2 regularization adds a penalty proportional to the square of each coefficient's magnitude multiplied by lambda. It does not force individual coefficients to become exactly zero; rather, it shrinks them toward zero while keeping most nonzero values intact.

  - Mathematically, L2 regularization leads to smaller changes in the coefficients compared to L1 regularization when there are already significant differences among coefficients. Therefore, L2 tends to preserve larger coefficients relative to L1.

### Sparsity

- **Sparsity** refers to the property of having few or no elements being zero in the solution vector. Both L1 and L2 regularization encourage sparsity through different mechanisms:

  - **L1 Regularization** promotes sp

**Fine-Tuned Tutor:**
### Difference Between L1 and L2 Regularization

**Geometry:**  
- **L1 (Sparsity):** Encodes a sparse solution where many coefficients are zero.
- **L2 (Smoothness):** Smoothes out solutions with small changes.

**Optimization:**  
- **L1:** Hard constraint on nonzero entries; convex but slow to converge.
- **L2:** Soft penalty that encourages smoothness; nonconvex but faster convergence.

</details>

### [Answer Question] `Answer the question: Why do Transformers scale dot-product attention by 1/sqrt(d_k), and what happens without scaling?`
- **Base:** P=1.00, R=0.33, F1=0.50, 31.24s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.33, F1=0.50, 17.79s (196 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
Transformers use a technique called scaled-dot product attention to improve efficiency in their neural network operations. The reason for this is that it helps with numerical stability during matrix multiplication.

### Scaled Dot-Product Attention

In standard dot-product attention (also known as self-attention or multi-head attention), each element of the query vector \( Q \) is multiplied by every element of the key vector \( K \). This results in a dense matrix-vector multiplication:

\[ V = QK^T / d_k \]

where:
- \( Q \) is the query tensor,
- \( K \) is the key tensor,
- \( V \) is the value tensor,
- \( d_k \) is the dimensionality of the keys.

The result is then normalized using the square root of the number of dimensions (\(d_k\)):

\[ V_{ij} = \frac{Q_i K_j}{\sqrt{d_k}} \]

This normalization ensures that all elements have approximately equal weight when summed over rows or columns. Without scaling, if one term was much larger than others, it would dominate the sum, leading to instability due to overflow or underflow issues.

By dividing each element by \( \sqrt{d_k} \), we ensure that no single term dominates, making the computation more stable and efficient.

### What Happens Without Scaling?

If you were to perform the same operation but without scaling, you'd end up with something like:

\[ V_{ij} = Q_i K_j \]

Without any form of normalization, there's no guarantee that terms will

**Fine-Tuned Tutor:**
### Question:
Why does Transformer use $QK^T/S$ instead of just $QK^T$, and why is this better?

### Answer:

The key idea behind self-attention in transformers (and other neural networks) is to compute a weighted sum over all positions that best captures information about both past and future context.

**Without Scaling:** $$\text{softmax}(QW/K)=\frac{\mathbf{q}^\top \mathbf{k}}{\sqrt{d_k}}$$

This results in each position's weights being dominated by its own neighbors because they have higher similarity scores than distant ones.
  
**With Scaling:** $$\text{softmax}\left(\frac{Q}{\sqrt{d_k}} W / K\right)\approx \frac{\mathbf{q}^\top \mathbf{k}}{\sqrt{d_k}}$$

Now every point gets roughly equal weight from others; distances matter equally again.

</details>

### [Answer Question] `Answer the question: How does RMSNorm differ from standard Layer Normalization in modern LLMs?`
- **Base:** P=1.00, R=0.75, F1=0.86, 30.93s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.75, F1=0.86, 7.76s (86 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
RMSNorm (Root Mean Square Norm) is a normalization technique that has been introduced to address some of the limitations of traditional layer normalization techniques used in large language models like those based on transformers. Standard Layer Normalization involves normalizing activations across all dimensions of each tensor, which can lead to issues such as exploding or vanishing gradients during training.

In contrast, RMSNorm uses Root Mean Squared Error instead of mean squared error for normalization. This means it calculates the root mean square value rather than just the average value over time steps. The formula for RMSNorm is:

\[ \text{Normalized Value} = \frac{\text{Value}}{\sqrt{\sum_{t=1}^{T}{\left(\frac{\text{Value}_t}{\mu}\right)^2}}} \]

where \( T \) is the number of timesteps, \( \mu \) is the moving average of past values, and \( \text{Value}_t \) represents the value at timestep \( t \).

The key differences between RMSNorm and standard Layer Normalization include:
1. **Different Metric**: RMSNorm uses Root Mean Squared Error while standard Layer Normalization uses Mean Squared Error.
2. **Normalization Across Time Steps**: In RMSNorm, only the current value's contribution to the sum is considered; in standard Layer Normalization, contributions from previous timesteps are also taken into account.
3. **Impact on Gradient Flow**: Since RMSNorm focuses more on recent data points, it might help mitigate problems related to gradient explosion by giving less weight to older information compared to

**Fine-Tuned Tutor:**
### **RMSNorm vs Standard Layer Norm**
- **Standard Layer Norm** normalizes activations across all channels.
- **RMSNorm** uses a running mean of squared norms to scale activations.

**Key Differences:**  
1. **Scaling**: RMSNorm scales differently for each channel; Layer Norm averages over all channels.
2. **Stability**: RMSNorm is more stable during training due to its adaptive scaling mechanism.

</details>

### [Generate Example] `Generate a worked example: Perform one forward and backward pass for a single linear neuron with Mean Squared Error (MSE) loss.`
- **Base:** P=1.00, R=0.75, F1=0.86, 30.6s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.50, F1=0.67, 19.55s (220 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
Sure! Let's go through the process of performing both a forward and backward pass on a simple linear neural network using Mean Squared Error (MSE) as our loss function.

### Step 1: Define the Linear Neuron

A linear neuron is defined by its input features \( x \), weights \( w \), bias \( b \), and output \( y = wx + b \).

For this example:
- Input feature vector \( x = [x_1, x_2] \)
- Weights \( w = [w_1, w_2] \)
- Bias \( b = -5 \)

The activation equation becomes:
\[ y = w_1 x_1 + w_2 x_2 - 5 \]

### Step 2: Forward Pass

In the forward pass, we compute the prediction before applying any non-linear transformation or loss calculation.
1. **Compute the weighted sum**:
   \[ z = w_1 x_1 + w_2 x_2 \]
   
2. **Add the bias term**:
   \[ z = w_1 x_1 + w_2 x_2 - 5 \]

3. **Apply the sigmoid activation function** (if applicable):
   Since it’s just a linear neuron without an activation function in this case, no further steps are needed.

4. **Calculate the predicted value**:
   \[ y_{\text{predicted}} = z \]

Let's assume some values for simplicity:
- \( x_1 = 0.5 \

**Fine-Tuned Tutor:**
### Worked Example

**Input:** $x = [1, 2]$, $\theta = [-0.5, -1]$.

#### Forward Pass:
$$z = \theta^T x = (-0.5)(1) + (-1)(2) = -3,$$
$$\hat{y} = g(z) = e^{-3}, L(x; y) = -(e^{-3})y.$$

#### Backward Pass:
$$L'(x;\hat{y}) = \frac{\partial}{\partial z}(-(e^{-3})y) = -e^{-3}\cdot(-1)y = ye^{-3};$$
$$\nabla_{\theta}L(x;y) = (\nabla_zg)^{-1}L'(x;\hat{y}) = \left(\begin{array}{cc}
-1 & 0 \\
0 & 1 
\end{array}\right)\left(\begin{array}{c}
-y\\
-x
\end{array}\right).$$

</details>

### [Generate Example] `Generate a worked example: Compute the Softmax probabilities and Cross-Entropy loss for logits [2.0, 1.0, 0.1] when class 0 is true.`
- **Base:** P=1.00, R=0.33, F1=0.50, 30.99s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.33, F1=0.50, 28.87s (319 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
To compute the softmax probabilities and cross-entropy loss given the logits \([2.0, 1.0, 0.1]\) where class 0 is considered to be true (i.e., \(p_0 = 1\)), follow these steps:

### Step 1: Compute the Softmax Probabilities

The softmax function converts raw scores into probability distributions over classes.

Given:
\[ p_0 = 1 \]
\[ p_1 = 2 \]
\[ p_2 = 0.1 \]

First, calculate the exponentials of each score:
\[ e^{p_0} = e^1 = e \approx 2.7183 \]
\[ e^{p_1} = e^2 \approx 7.3891 \]
\[ e^{p_2} = e^{-0.1} \approx 0.8564 \]

Next, normalize these values so that they sum up to 1.
\[ S = \frac{e^{p_0}}{\sum_{k=0}^{n} e^{p_k}} \]
where \( n \) is the number of classes.

Summing the exponents:
\[ \sum_{k=0}^{n} e^{p_k} = e + 7.3891 + 0.8564 \approx 10.2455 \]

Now, divide each exponential by this total sum:
\[ p_0' = \frac{e}{1

**Fine-Tuned Tutor:**
### Worked Example

**Given:** Logits $[2.0, 1.0, 0.1]$ with label $y = 0$.

#### Step 1: Compute $\exp(\mathbf{z})$
$$\begin{bmatrix}
e^{2} & e^{\log(2)} \\
e^{-1} & e^{\log(-1)} \\
e^{-0.1} & e^{\log(0.1)}
\end{bmatrix} \approx 
\begin{bmatrix}
7.389 & 1.45 \\
0.135 & -0.693 \\
0.817 & 0.063
\end{bmatrix}.$$

#### Step 2: Normalize to get Probabilities
$$P(y=0) = \frac{p_0}{p_0 + p_1}, P(y=1) = \frac{p_1}{p_0 + p_1} \rightarrow (0.76, 0.24).$$

#### Step 3: Calculate Loss Using Cross Entropy Formula
$$L_{CE}(y,\hat y) = -(y_i \log (\hat z_i)),$$
where $i = 0$. Thus,
$$L_{CE}(0, (0.76, 0.24)) = -0.76 \cdot \log(0.76) \approx 0.28.$$

</details>

### [Generate Example] `Generate a worked example: Evaluate tanh(0.0) and its derivative, and compute one gradient descent step for a single neuron y_hat = tanh(w*x) with x=1.0, w=0.0, target y=1.0, lr=0.1, and MSE loss 0.5*(y_hat - y)^2.`
- **Base:** P=1.00, R=0.67, F1=0.80, 32.78s (320 tok)
- **Fine-Tuned:** P=1.00, R=1.00, F1=1.00, 19.53s (215 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
To evaluate the hyperbolic tangent (tanh) function at \(x = 0\), we start by recalling that \(\text{tanh}(z)\) is defined as:
\[ \text{tanh}(z) = \frac{\sinh(z)}{\cosh(z)} = \frac{e^z - e^{-z}}{e^z + e^{-z}} \]

For \(z = 0\):
\[ \text{tanh}(0) = \frac{e^0 - e^{-0}}{e^0 + e^{-0}} = \frac{1 - 1}{1 + 1} = \frac{0}{2} = 0 \]

Next, let's find the derivative of \(\text{tanh}(z)\). The derivative of \(\text{tanh}(z)\) can be found using the quotient rule or recognizing it from the derivatives of exponential functions.

The derivative of \(\text{tanh}(z)\) is given by:
\[ \frac{d}{dz}\left[\text{tanh}(z)\right] = \frac{1}{\cosh^2(z)} \]
where \(\cosh(z) = \sqrt{1 + z^2}\).

At \(z = 0\):
\[ \frac{d}{dz}\left[\text{tanh}(z)\right]\bigg|_{z=0} = \frac{1}{\cosh^2(0)} = \frac{1

**Fine-Tuned Tutor:**
### Worked Example

**Step 1:** Compute `tanh(x)` at $x=0$.
$$\text{tanh}(0)=0.$$

**Step 2:** Calculate the partial derivatives of $\frac{\partial L}{\partial \theta}$:
$$\begin{align*}
&\frac{\partial L}{\partial \theta}=\left(\frac{x-y}{1+x^2}\right)\cdot\frac{\partial x}{\partial \theta}\\[6pt]
&=-\frac{1+y}{1+xy^2}.
\end{align*}$$

**Step 3:** Update weights using gradient descent rule:
$$w_{new}=w-\eta\frac{\partial L}{\partial \theta},\\[4pt]
\text{i.e., } w_{new}=0-(-0.1\times\frac{-1+1}{1+(1)(1)^2})\\[8pt] 
\Rightarrow w_{new}=0.09.$$

</details>

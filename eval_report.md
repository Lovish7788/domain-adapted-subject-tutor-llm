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
| **Concept Recall** | 73.2% | **57.6%** | `-15.6 pp` |
| **Concept F1-Score** | 83.0% | **69.0%** | `-14.0 pp` |
| **Tutor Structure Accuracy** | 88.9% | **100.0%** | `+11.1 pp` |
| **Avg Response Latency (s)** | 32.27s | **17.06s** | `-15.21s` |
| **Throughput (tokens/s)** | 10.07 | **11.22** | `+1.15` |

## 3. Side-by-Side Generation Samples

### [Explain Concept] `Explain the concept: Artificial Neuron (Perceptron)`
- **Base:** P=1.00, R=1.00, F1=1.00, 45.01s (320 tok)
- **Fine-Tuned:** P=1.00, R=1.00, F1=1.00, 9.57s (108 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
The artificial neuron or perceptron is a fundamental building block in neural networks that processes information by performing linear combinations of inputs followed by applying an activation function to produce an output. This simple yet powerful model forms the basis for more complex neural network architectures.

### Conceptual Overview

1. **Input Layer**: The input layer receives data from various sources.
2. **Weighted Sum**: Each input value is multiplied by a corresponding weight. These weights represent how important each feature is relative to the target variable.
3. **Bias Term**: A bias term adds a constant offset to the weighted sum before passing it through the activation function.
4. **Activation Function**: The final result is passed through an activation function like the Sigmoid, ReLU, or Tanh functions which introduce non-linearity into the computation.
5. **Output Layer**: The output can be used as-is if no further processing is needed, or it can feed back into other neurons within the same layer or even different layers depending on the architecture.

### Mathematical Representation

Let's denote:
- \( x_i \): Input features at time \( i \)
- \( w_i \): Weight associated with input feature \( x_i \)
- \( b \): Bias term
- \( y = f(\sum_{i=1}^n w_i x_i + b) \)

Here, \( n \) represents the number of input features, \( f \) is typically the sigmoid function:

\[ f(x) = \frac{1}{1+e^{-x}} \]

This function maps any real-valued input

**Fine-Tuned Tutor:**
### Perceptrons

**Definition:** A single-layer neural network with one neuron.

**Equation:** $y = \sigma(\sum_{i=1}^n w_i x_i + b)$ where $\sigma$ is a non-linear activation function like sigmoid or tanh.

**Training:** Adjust weights to minimize error via gradient descent.
- **Bias ($b$):** Shifts decision boundary without changing slope.
- **Learning Rate ($\alpha$):** Controls how much we update each weight per iteration.

</details>

### [Explain Concept] `Explain the concept: Self-Attention Mechanism`
- **Base:** P=1.00, R=1.00, F1=1.00, 30.7s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.60, F1=0.75, 15.96s (183 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
The self-attention mechanism is a key component in neural network architectures that enable models to focus on different parts of their input data during processing. This technique allows for more efficient information retrieval by enabling each part of the input to influence other parts based on its similarity or relevance.

### How It Works

1. **Input Representation**: The first step involves representing your input as a matrix (often called `Q`, `K`, and `V`), where:
   - \( Q \) represents queries,
   - \( K \) represents keys,
   - \( V \) represents values.

2. **Similarity Calculation**:
   Each query vector \( q_i \) can be compared with all key vectors using dot products. These comparisons help determine how strongly one element influences another.
   
3. **Normalization**:
   To avoid over-reliance on elements closer together in the sequence, normalization steps like softmax are applied to these scores. This ensures that high similarities have higher weights while low similarities get lower weights.

4. **Weighted Summation**:
   After normalizing, you multiply each normalized score by the corresponding value from the same position in the value vector (`v_j`). Then sum up these weighted sums across all positions:

\[ w_{ij} = \frac{q_i^T v_j}{\sqrt{d_k}} \]

5. **Output Vector**:
   Finally, this summation results in a single output vector which captures important features relevant to both the current query and key.

6. **Self-Attention Output**:
   The final result combines

**Fine-Tuned Tutor:**
### Self-Attention Mechanism

**Key Idea:** Each token $x_i$ is weighted by all other tokens to produce a vector of weights for each position.

$$\textbf{Q} = \sum_{j=1}^N W_q x_j \\ \textbf{K} = \sum_{k=1}^N W_k x_k \\ \textbf{V} = \sum_{l=1}^N W_v x_l \\ \textbf{O}_i = \frac{\exp(\textbf{W}_{q,k}\cdot (\textbf{Q}_i + \textbf{K}_i))}{\sum_{m=1}^N \exp(\textbf{W}_{q,m}\cdot (\textbf{Q}_i + \textbf{K}_i))} \textbf{V}_i$$

</details>

### [Explain Concept] `Explain the concept: GELU Activation Function`
- **Base:** P=1.00, R=0.67, F1=0.80, 31.06s (320 tok)
- **Fine-Tuned:** P=1.00, R=1.00, F1=1.00, 10.02s (102 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
The GELU (Gaussian Error Linear Unit) activation function is a mathematical formula used in neural networks to introduce non-linearity into the model's output. It was introduced by Google as part of their TensorFlow library.

### Definition:
The GELU equation can be written as:

\[ \text{gelu}(x) = 0.5 x(1 + \tanh(\sqrt{\frac{2}{\pi}} \cdot x)) \]

Where \( x \) represents the input value from your network’s hidden layer or neuron.

### Explanation:
- **\( x \)**: This is the input value that has passed through the previous layer.
  
- **\( \tanh(x) \)**: The hyperbolic tangent function applied element-wise to each element of the tensor `x`. 

- **\( \sqrt{\frac{2}{\pi}} \cdot x \)**: A scaling factor derived from the inverse error function (`erf`), which helps normalize the tanh values between -1 and 1.

- **\( 0.5 \times x \)**: Multiplies the scaled tanh result with half so that it lies within the range [0, 1].

- **\( 1 + \tanh(\sqrt{\frac{2}{\pi}} \cdot x) \)**: Adds one to the scaled tanh result before multiplying by half again to ensure the final output remains within the desired range.

This results in a smooth curve where the slope changes gradually at zero, unlike the S-shaped sigmoidal curves like

**Fine-Tuned Tutor:**
### **GELU (Guassian Error Linear Unit)**
**Definition:** A smooth approximation of ReLU.
**Formula:** $gelu(x)=\frac{1}{2}x(1+e^{-t})$ where $t=\sqrt{\ln 4}$.

**Properties:**
- Smooth transition between linear ($ReLU$) and hyperbolic tangent ($Tanh$).
- Scales activations similarly to a normal distribution.
- Avoids exploding gradients in deep networks.

</details>

### [Answer Question] `Answer the question: What is the difference between L1 and L2 regularization in terms of geometry, sparsity, and optimization?`
- **Base:** P=1.00, R=0.75, F1=0.86, 32.31s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.25, F1=0.40, 13.01s (146 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
L1 (Least Absolute Shrinkage and Selection Operator) and L2 (Ridge Regression) regularizations are two common techniques used to prevent overfitting by adding a penalty term to the loss function during training.

### Geometry

- **L1 Regularization**:
  - In geometric terms, L1 regularization adds a constraint that encourages sparse solutions.
  - It works by setting all but one feature's coefficients to zero, effectively performing feature selection.
  
- **L2 Regularization**:
  - For L2 regularization, it also imposes a norm on the weights vector, but this time with respect to the Euclidean distance.
  - This results in each weight being penalized equally regardless of its magnitude or sign.
  
In summary, L1 regularization tends to create sparse models where only some features have non-zero coefficients, while L2 regularization creates more balanced models where no single feature has a significant coefficient.

### Sparsity

- **Sparsity**: Both L1 and L2 regularization can lead to sparse models because they encourage certain features to be set to zero. However, how much sparsity is achieved depends on the specific implementation and parameters chosen for these methods.
  
- **L1 Regularization** typically achieves higher levels of sparsity as it forces many coefficients to exactly zero, which means fewer features will contribute significantly to predictions. The number of zeros produced varies depending on the dataset size relative to the number of features selected.

- **L2 Regularization** generally leads to less severe sparsity; most coefficients remain nonzero, although their values may decrease slightly due to the added

**Fine-Tuned Tutor:**
### Difference Between L1 and L2 Regularization

**Geometry:**  
- **L1 (Sparsity):** Encodes sparse solutions by setting many weights to zero.
- **L2 (Smoothness):** Smoothly shrinks all coefficients towards 0.

**Sparsity:**  
- **L1:** Sparsest solution but can be unstable due to large penalty for small weight changes.
- **L2:** More stable with a trade-off between smoothness and sparsity.

**Optimization:**  
- **L1:** Non-differentiable at zeros leads to saddle points; gradient descent may get stuck or diverge.
- **L2:** Differentiable everywhere makes training more robust against local minima.

</details>

### [Answer Question] `Answer the question: Why do Transformers scale dot-product attention by 1/sqrt(d_k), and what happens without scaling?`
- **Base:** P=1.00, R=0.67, F1=0.80, 31.41s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.33, F1=0.50, 20.82s (236 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
In transformer models like those used in language processing tasks (e.g., BERT or GPT-3), the self-attention mechanism is a key component that allows for efficient computation of weighted sums across different positions within sequences.

The core idea behind this approach is to compute how much each position "looks" at other positions in the sequence. This can be thought of as measuring similarity between elements based on their relative positions. The use of dot product attention helps capture these positional relationships effectively but does not inherently handle non-linearities well due to its linear nature with respect to weights.

### Scaling Dot Product Attention

To address some limitations of dot product attention, transformers introduce a technique called **softmax normalization**. Specifically, they multiply the output of the dot product operation by `1 / sqrt(d_k)`, where:
- \( d_k \) represents the dimensionality of the keys (i.e., number of distinct words).

This multiplication serves two main purposes:

1. **Normalization**: It normalizes the values so that they sum up to one when summed over all possible keys.
2. **Non-linearity Handling**: By applying softmax, it ensures that the model's predictions remain bounded and avoid exploding gradients during training.

Without scaling, the dot product would simply return a value between -∞ and +∞ depending on the magnitudes of the input vectors. Without any form of normalization, such large outputs could lead to numerical instability issues during backpropagation, making optimization difficult.

### Example Calculation

Let’s consider a simple example using the formula for scaled dot product attention:

Given two matrices representing queries (`Q

**Fine-Tuned Tutor:**
### Question:
Why do Transformers scale dot-product attention by $1/\sqrt{d_k}$, and what happens without scaling?

**Key Insight:** Scaling helps avoid numerical instability in matrix multiplication.

---

### Worked Example:

Given two matrices $\mathbf{Q} \in \mathbb{R}^{(H \times d)}$ (query) and $\mathbf{K} \in \mathbb{R}^{(D \times d)}$ (key), compute their scaled dot product as follows:

$$\frac{\mathbf{Q}^T \cdot \mathbf{K}}{\sqrt{d_K}} = \sum_{i=0}^{d-1}\left(\sum_j Q_i K_j\right)^2 / \sqrt{d_K}.$$

Without scaling ($\sqrt{d_K}$ instead of $1/\sqrt{d_K}$):

$$\mathbf{Q}^\top \mathbf{K} = \sum_{j=0}^{d-1} (\sum_i Q_i K_j)d,$$
which is numerically unstable due to large intermediate sums.

</details>

### [Answer Question] `Answer the question: How does RMSNorm differ from standard Layer Normalization in modern LLMs?`
- **Base:** P=1.00, R=0.75, F1=0.86, 29.74s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.75, F1=0.86, 9.83s (110 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
RMSNorm (Root Mean Square Norm) is a normalization technique that differs significantly from standard Layer Normalization in several key aspects when applied to large language models like those used in state-of-the-art natural language processing tasks.

### Standard Layer Normalization:
Standard Layer Normalization was introduced by He et al. in 2015 as part of their paper "Batch Normalization: Accelerating Deep Network Training." It normalizes each feature channel independently using the following formula:

\[ \text{Normalized Feature} = \frac{\text{Feature} - \mu}{\sqrt{\sigma^2 + \epsilon}} \]

where:
- \( \mu \) is the mean,
- \( \sigma^2 \) is the variance,
- \( \epsilon \) is a small constant for numerical stability.

This method works well with feedforward neural networks where features can be considered independent or nearly so. However, it has limitations when dealing with deep convolutional neural network architectures because the channels may not be statistically independent due to spatial dependencies between them.

### RMSNorm:
RMSNorm addresses some of these issues by introducing Root Mean Squared Value instead of just the mean value. The normalized feature becomes:

\[ \text{Normalized Feature} = \frac{\text{Feature} / \max(\text{Feature})}{\sqrt{\sum_{i=1}^{n} (\log(x_i))^2}} \]

Here's how RMSNorm differs from standard Layer Normalization:

1. **Incorporation of Logarithmic Values**: Instead of simply taking the mean and

**Fine-Tuned Tutor:**
### **RMSNorm vs Standard Layer Norm**
**Q:** What is the difference between `rmsnorm` (a variant of layer norm) and regular layer norm?
- **Key Difference**: RMSNorm uses a running mean variance to normalize activations.
- **Example**: In [this paper](https://arxiv.org/abs/2106.09648), authors use $x \gets x - (\mu / \sqrt{v})^T$ instead of just $\frac{x}{\sigma}$.

---

</details>

### [Generate Example] `Generate a worked example: Perform one forward and backward pass for a single linear neuron with Mean Squared Error (MSE) loss.`
- **Base:** P=1.00, R=0.75, F1=0.86, 29.43s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.25, F1=0.40, 17.76s (207 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
Sure! Let's go through the process of performing a forward and backward pass for a single linear neuron using Mean Squared Error (MSE) as our loss function.

### Step 1: Forward Pass

The forward pass involves computing the output of the neural network given input data. For a simple linear neuron, this is straightforward because it only has one node that takes in inputs \(x\) and produces an output \(y\).

#### Input Data:
Let’s say we have an input vector \(\mathbf{x} = [2, -3]\). We want to compute the output of the neuron when its weights are set to \([0.5, 0.7]\).

#### Weighted Sum:
First, calculate the weighted sum before applying any activation function. The formula is:

\[ z = w_1 x_1 + w_2 x_2 \]

Substitute the values from your problem:

\[ z = 0.5 \cdot 2 + 0.7 \cdot (-3) \]
\[ z = 1 - 2.1 \]
\[ z = -1.1 \]

So, after the forward pass, you get the value \(z = -1.1\), which will be used as the input to the sigmoid or ReLU activation function if applicable.

### Step 2: Backward Pass

The backward pass computes how much each weight should change based on the error made during training. This helps adjust the weights so that future predictions are more correct.

#### Compute Loss:
Given the target label \(t =

**Fine-Tuned Tutor:**
### Worked Example

**Input:** $x = [1, 2]$, $\theta = [-0.5, -0.3]$.

#### **Forward Pass**
$$z_1 = x \cdot \theta^T + b = (-0.5)(1) + (-0.3)(2) + b = -0.7 + b.$$
$$a_1 = g(z_1) = e^{-0.7} \approx 0.4968,$$ where $g(x)$ is the sigmoid function.
$$L_{\text{forward}}(y, a_1) = L(y; a_1) = \frac{(y-a_1)^2}{2},$$ where $y=1$. Thus,
$$L_{\text{forward}}(1, 0.4968) = \frac{(1-0.4968)^2}{2} \approx 0.023.$$

</details>

### [Generate Example] `Generate a worked example: Compute the Softmax probabilities and Cross-Entropy loss for logits [2.0, 1.0, 0.1] when class 0 is true.`
- **Base:** P=1.00, R=0.33, F1=0.50, 30.47s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.33, F1=0.50, 27.75s (320 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
To compute the softmax probabilities and cross-entropy loss given the logits \([2.0, 1.0, 0.1]\) where class 0 is considered as true (i.e., \(y = 0\)), follow these steps:

### Step 1: Compute the Softmax Probabilities

The softmax function converts any real-valued vector into a probability distribution over multiple classes.

Given logits:
\[ \mathbf{z} = [2.0, 1.0, 0.1] \]

First, calculate the exponentials of each element in the logits array to normalize them so that their sum equals one.
\[ e^{\mathbf{z}} = [e^{2}, e^{1}, e^{0.1}] \]
Using approximate values from the exponential function:
\[ e^{2} \approx 7.389 \]
\[ e^{1} \approx 2.718 \]
\[ e^{0.1} \approx 1.128 \]

Now, divide each value by the sum of all elements to get the normalized probabilities:
\[ p_0 = \frac{e^{2}}{e^{2} + e^{1} + e^{0.1}} \]
\[ p_1 = \frac{e^{1}}{e^{2} + e^{1} + e^{0.1}} \]
\[ p_2 = \frac{e^{0.1}}{e^{2} + e^{1} + e

**Fine-Tuned Tutor:**
### Worked Example

**Given:** 
$$\textbf{logits} = \begin{bmatrix}
    2.0 \\
    1.0 \\
    0.1
\end{bmatrix}, \quad \textbf{true label} = 0.$$

#### Step 1: Compute $\exp(\mathbf{x})$
$$e^{x_0} &= e^{\color{red}{2}} \approx 7.389,$$
$$e^{x_1} &= e^{\color{blue}{1}} \approx 2.718,$$
$$e^{x_2} &= e^{\color{green}{0.1}} \approx 1.105.$$

#### Step 2: Normalize to get Probabilities
$$p_{\text{softmax}(0)} = \frac{e^{x_0}}{\sum_i e^{x_i}} \approx \frac{7.389}{7.389 + 2.718 + 1.105} \approx 0.644,$$
$$p_{\text{softmax}(1)} = \frac{e^{x_1}}{\sum_i e^{x_i}} \approx \frac{2.718}{7.389 + 2.718 + 1.105} \approx 0.208,$$
$$p_{\text{softmax}(2)} = \

</details>

### [Generate Example] `Generate a worked example: Evaluate tanh(0.0) and its derivative, and compute one gradient descent step for a single neuron y_hat = tanh(w*x) with x=1.0, w=0.0, target y=1.0, lr=0.1, and MSE loss 0.5*(y_hat - y)^2.`
- **Base:** P=1.00, R=0.67, F1=0.80, 30.32s (320 tok)
- **Fine-Tuned:** P=1.00, R=0.67, F1=0.80, 28.82s (320 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
To evaluate the hyperbolic tangent (tanh) function at \(x = 0\), we use the formula:
\[ \text{tanh}(x) = \frac{\sinh(x)}{\cosh(x)} = \frac{(e^x + e^{-x})}{(e^x - e^{-x})} \]
For \(x = 0\):
\[ \text{tanh}(0) = \frac{e^0 + e^{-0}}{e^0 - e^{-0}} = \frac{1+1}{1-1} = \infty \]

The derivative of the hyperbolic tangent is given by:
\[ \frac{d}{dx}\left(\text{tanh}(x)\right) = \frac{1-\text{tanh}^2(x)}{\text{tanh}^3(x)} \]
At \(x = 0\):
\[ \frac{d}{dx}\left(\text{tanh}(x)\right)|_{x=0} = \frac{1-\text{tanh}^2(0)}{\text{tanh}^3(0)} = \frac{1-1}{1} = 0 \]

Now let's consider the neural network model where \(y\) is the output from this activation function applied to some input \(x\). The goal is to minimize the mean squared error (MSE) between the predicted value \(y^{hat}\) and the actual value \(y\).

Given that

**Fine-Tuned Tutor:**
### Worked Example

**Step 1:** Compute `tanh(0.0)`.

$$ \text{tanh}(0.0) = 0.0 $$

**Step 2:** Find the partial derivatives of $f$ at $(x,w)$:

$$\frac{\partial f}{\partial x} = (w^T + I)(I-w^Tx)\nabla_x\tanh(x),\\ 
\frac{\partial f}{\partial w} = (\mathbf{1}-x^\top\nabla_y\tanh(x))\odot(\nabla_x\tanh(x)).$$

Here $\nabla_y\tanh(x)=1-x^2$, so we have:
- **Gradient wrt $x$:**
  $$\nabla_x\tanh(x) = \begin{bmatrix}
    1 \\
    1 \\
    1 \\
    \vdots \\
    1 \\
  \end{bmatrix},$$
- **Gradient wrt $w$:**
  $$\nabla_w\tanh(x) = \begin{bmatrix}
    1 & 3 & 5 & \dots & 97 \\
  \end{bmatrix}\cdot\left[\begin{array}{c}
    0.4 \\
    0.8 \\
    1.2 \\
    \vdots \\
    200 \\
  \end{array}\right].$$

**Step 3:** Perform one update using SGD.

</details>

# Offline A/B Evaluation Report: Accuracy, Precision, Recall, F1 & Latency

## 1. Validation Token-Level Metrics (`val.jsonl` — Assistant Tokens Only)

| Metric | Base (`Qwen2.5-1.5B-Instruct`) | Fine-Tuned QLoRA (`./lora_adapter`) | Delta |
| :--- | :---: | :---: | :---: |
| **Validation Loss** | 1.5478 | **1.4010** | `-0.1468` |
| **Validation Perplexity** | 4.70 | **4.06** | `-13.7%` |
| **Top-1 Next-Token Accuracy** | 66.77% | **67.08%** | `+0.31 pp` |
| **Top-5 Next-Token Accuracy** | 85.66% | **86.91%** | `+1.25 pp` |
| **Macro Token Precision** | 52.03% | **50.88%** | `-1.15 pp` |
| **Macro Token Recall** | 51.81% | **50.99%** | `-0.82 pp` |
| **Macro Token F1** | 50.38% | **49.59%** | `-0.79 pp` |

## 2. 9-Prompt Subject Tutor Rubric Benchmark (3 per Mode)

| Metric | Base Model | Fine-Tuned QLoRA | Delta |
| :--- | :---: | :---: | :---: |
| **Concept Precision** | 88.9% | **96.3%** | `+7.4 pp` |
| **Concept Recall** | 69.1% | **65.7%** | `-3.3 pp` |
| **Concept F1-Score** | 75.0% | **76.3%** | `+1.4 pp` |
| **Tutor Structure Accuracy** | 100.0% | **88.9%** | `-11.1 pp` |
| **Avg Response Latency (s)** | 42.22s | **60.55s** | `+18.33s` |
| **Throughput (tokens/s)** | 8.30 | 5.58 | `-2.72` |

## 3. Side-by-Side Generation Samples

### [Explain Concept] `Explain the concept: Artificial Neuron (Perceptron)`
- **Base:** P=1.00, R=1.00, F1=1.00, 41.68s (350 tok)
- **Fine-Tuned:** P=1.00, R=0.50, F1=0.67, 55.05s (322 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
An artificial neuron or perceptron is a fundamental building block in neural networks used for processing information. It's designed to mimic the behavior of biological neurons by performing computations on input data using weights that represent strengths of connections between inputs.

### Basic Concept

1. **Input Layer**: The first layer receives raw data as inputs.
2. **Weights**: Each input has associated "weights" which determine how much influence each input should have on the output.
3. **Bias Term**: A bias term adds a constant value to the weighted sum before applying the activation function.
4. **Activation Function**: This non-linear transformation converts the linear combination into a binary decision or continuous value representing some kind of classification or prediction.
5. **Output Layer**: Produces the final result based on whether the activation function outputs above/below a threshold.

### Mathematical Representation

Let \( x_1, x_2, \ldots, x_n \) be the n-dimensional vector of inputs with corresponding weights \( w_1, w_2, \ldots, w_m \). Bias can also be represented as \( b \).

The weighted sum before applying the activation function is given by:
\[ z = \sum_{i=1}^{m} w_i x_i + b \]

Where:
- \( m \) is the number of weights,
- \( b \) is the bias term.

After adding the bias term, we apply the sigmoid activation function (commonly used):
\[ y = \sigma(z) = \frac{1}{1 + e^{-z}} \]
where \( \sigma \) represents the Sigmoid function.

### Decision Making Process

If \( y > 0.5 \), it indicates a positive class

**Fine-Tuned QLoRA Tutor:**
An artificial neuron or perceptron is a simple model of how neurons in biological brains work. It's used as part of neural networks to perform classification tasks such as image recognition.

### Basic Concept

1. **Input Layer**: Each input value goes into the network.
2. **Weighted Sum**: The inputs multiply by weights that represent their importance for the output. These values can be positive or negative depending on whether they're considered "good" or "bad".
3. **Bias Term**: A bias term adds a constant amount regardless of the input; it helps shift the line up/down if needed.
4. **Sigmoid Function**:
   - If `bias + weighted sum` > 0 : Output = 1 
   - Else : Output = 0 

5. **Output Layer**: This gives us our final prediction about what kind of object we’re looking at.

### Example Calculation:

Let’s say you have two features (inputs), X1=1, X2=2, with corresponding weights w1=-0.5, w2=0.7, and biases b1=1, b2=0 respectively.

- Weighted sum: (-0.5*1)+(-0.7*2)= -1.9  
- Bias: 1+0 = 1  
- Sigmoid function: Since -1.9 < 0, sigmoid(1) ≈ 0  

So your output would be approximately zero indicating this particular combination doesn't match any known category.

This process continues through many layers until the desired outcome is achieved.

</details>

### [Explain Concept] `Explain the concept: Self-Attention Mechanism`
- **Base:** P=1.00, R=0.80, F1=0.89, 42.0s (350 tok)
- **Fine-Tuned:** P=1.00, R=1.00, F1=1.00, 64.4s (350 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
The self-attention mechanism is a key component in transformer models, particularly within neural network architectures designed to process sequential data such as text or audio. It allows for efficient computation of attention scores between different elements (tokens) in a sequence without explicitly computing these scores across all pairs.

### How it Works

1. **Input Representation**: The input consists of sequences of tokens that need to be processed. Each token can have its own set of features like position embeddings, word vectors, etc.

2. **Self-Attention Scores**:
   - For each pair of tokens \(i\) and \(j\), there's a score calculated based on their similarity.
   - This score captures how much "attention" should be given by one token to another during processing.

3. **Normalization**:
   - To avoid over-reliance on any single feature, normalization steps ensure that the sum of weights assigned to each token equals 1. This prevents dominance from certain parts of the input.

4. **Weighting Tokens Based on Attention Scores**:
   - After applying softmax function to normalize the scores, we get weight values indicating how much importance each token has towards other tokens in the sequence.
   - These weights determine which part(s) of the input will influence others more heavily when calculating final output predictions.

5. **Output Computation**:
   - Using weighted sums with corresponding normalized scores, compute outputs at each layer of the model. Summarizing this information helps capture dependencies among inputs effectively.

6. **Layer Normalization**:
   - Similar to standard feedforward networks, layers often include batch norm operations after activation functions to stabilize learning dynamics.

7. **Concatenation/Pooling**:
   - Finally, concatenate or pool the results

**Fine-Tuned QLoRA Tutor:**
The self-attention mechanism is a key component in transformer-based models for natural language processing (NLP) tasks such as machine translation or question answering systems. It allows the model to focus on different parts of its input sequence during attention.

### How it works:

1. **Self-Attention Matrix**: Each token \( i \) has a vector representation \( x_i \). The matrix \( A_{ij}^{(t)} = \frac{e^{-\frac{\|x_j - x_i\|^2}{r}}}{d_k}\), where \( d_k \) is typically set to 64, represents how much each word should be weighted with respect to another one at position \( j \).

2. **Normalization**: This normalization ensures that all values sum up to 1 over time, preventing any single element from dominating the output.

3. **Dot Product Attention**:
   - For two tokens \(i\) and \(j\):
     \[
     \text{Score}(i,j)=A_{ij}^{(t)}
     \]
   - To compute this score, we use the dot product between vectors representing these words.
   
4. **Softmax Function**: 
   - After computing scores, apply softmax function to get probabilities:
     \[
     P(i,j) = \frac{exp(\text{Score}(i,j))}{\sum_{k=1}^n exp(\text{Score}(i,k))}
     \]

5. **Output Vector**:
   - Multiply the normalized weights by their respective vectors to obtain the final context vector:
     \[
     C_t = \sum_{j=1}^n w_{ij} x_j
     \]

</details>

### [Explain Concept] `Explain the concept: RMSProp Optimizer`
- **Base:** P=1.00, R=1.00, F1=1.00, 41.06s (350 tok)
- **Fine-Tuned:** P=0.67, R=0.67, F1=0.67, 49.23s (274 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
RMSprop is a variant of the Stochastic Gradient Descent (SGD) optimization algorithm that helps in training neural networks by dynamically adjusting learning rates for each parameter during the training process. It addresses some limitations of traditional SGD methods such as vanishing or exploding gradients.

### Key Concepts:

1. **Stochastic Gradient Descent (SGD)**:
   - Involves computing the gradient at random mini-batches.
   - This can lead to unstable updates if one batch has very high variance compared to others.
   
2. **Vanishing Gradients**:
   - Occurs when the update steps become too small due to large negative values in the gradient descent direction.
   - Can cause the model's weights to converge towards zero, leading to underfitting.

3. **Exploding Gradients**:
   - Happens when the update steps grow larger than the maximum value representable in the data type used (e.g., 64-bit floating point numbers).
   - Causes numerical instability and loss of precision.

### The Problem with Traditional SGD:

Traditional SGD does not adaptively adjust its learning rate based on past performance. If it encounters a particularly difficult part of the dataset early in training, all parameters will be updated using this same learning rate, which may result in slow convergence or even divergence.

### How RMSprop Addresses These Issues:

- **Root Mean Squared Error (RMSE)**: Instead of just taking the mean absolute error (MAE), RMSprop uses RMSE as the measure of how far away predictions are from actuals.
  
- **Adaptive Learning Rate**: RMSprop maintains a running average of squared gradients over time. When updating the weight vector, it divides the change in the weight vector by the

**Fine-Tuned QLoRA Tutor:**
The Root Mean Squared Propagation (RMSprop) optimizer is a variant of Adam that uses mean squared error as its loss function instead of cross-entropy. It was introduced by Yann LeCun et al in 2016 to address some limitations of Adam.
In contrast with Adam which has two momentum terms - one for each parameter update direction, RMSprop only has one momentum term but it's used on both parameters. This means that RMSprop can be seen as a form of adaptive learning rate method where the magnitude of updates depends on past history rather than just current gradient information like Adam does.
One key difference between RMSprop and Adam is that RMSprop doesn't use any bias correction when updating weights during training. Instead, it simply scales the gradients based on their magnitudes using a decay factor called epsilon. The decay factor helps prevent exploding or vanishing gradients while also making the optimization process more stable.
Another important feature of RMSprop is that it applies weight clipping at every iteration. Weight clipping limits the absolute value of model weights so they don't grow too large after many iterations. This prevents overfitting and allows the network to converge faster towards a solution.
Overall, RMSprop provides a good balance between stability and efficiency compared to other optimizers such as Adam. However, it may not always perform better depending on specific problem characteristics.

</details>

### [Answer Question] `Answer the question: What is the difference between L1 and L2 regularization in terms of geometry, sparsity, and optimization?`
- **Base:** P=1.00, R=0.75, F1=0.86, 41.45s (350 tok)
- **Fine-Tuned:** P=1.00, R=0.75, F1=0.86, 61.9s (350 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
L1 (Least Absolute Shrinkage and Selection Operator) and L2 (Ridge Regression) regularizations are two common techniques used to prevent overfitting by adding a penalty term to the loss function during training.

### Geometry:
- **L1 Regularization** involves using the absolute value of coefficients as the basis for penalizing large weights. This results in sparse solutions where many features can be set to zero.
  
  - In geometric terms, this means that after applying L1 regularization, you will have fewer non-zero parameters compared to standard regression models with no regularization. The solution space becomes more "spiky" or has more pronounced peaks and valleys due to the presence of zeros at some points.

- **L2 Regularization**, on the other hand, uses the squared magnitude of coefficients as the basis for penalizing large weights. This leads to feature selection but does not necessarily result in exactly zeroed out variables; it tends towards selecting only those features whose values remain above a certain threshold.

  - Geometrically, L2 regularization creates smoother landscapes because all coefficients except possibly one end up being shrunk slightly toward each other. It doesn't lead to exact sparsity like L1 but still encourages model simplicity through feature selection.

### Sparsity:
- **L1 Regularization** inherently promotes sparsity since setting multiple coefficients to zero effectively reduces dimensionality. This makes L1 useful for creating interpretable models where important predictors stand out clearly from unimportant ones.

- **L2 Regularization** also helps reduce complexity but generally does so indirectly via feature selection rather than directly reducing dimensions. While it may help select relevant features, its primary effect is less dramatic in achieving true sparsity across all coefficients.

### Optimization:
- Both

**Fine-Tuned QLoRA Tutor:**
L1 and L2 regularization both aim to penalize large weights in a model during training by adding a penalty term to the loss function. However, they do so differently.

**L1 Regularization (Lasso Regression):**

- **Geometry:** In high-dimensional spaces or when there's strong correlation among features, L1 regularization tends to shrink some coefficients exactly to zero.
  
  - This means that it can lead to feature selection as many variables may become effectively unimportant after applying this method.
  
- **Sparsity:** It encourages sparse solutions where only certain features contribute significantly to predictions while others have very small or no effect at all.
  
- **Optimization:** The objective function for L1 regularized models includes a sum of absolute values of the parameters rather than their squares. 

    - Minimizing such a function leads to more complex shapes like "spikes" on the parameter space instead of smooth curves.

**L2 Regularization (Ridge Regression):**

- **Geometry:** Unlike L1 which forces some coefficients to be exactly zero, L2 does not set any coefficient to zero but shrinks them towards each other.

  - This results in smoother weight distributions compared to L1 regularization because it doesn't force any variable out completely from consideration.

- **Sparsity:** While less effective than L1 due to its inability to make some coefficients exactly zero, L2 still helps reduce overfitting through shrinking effects across multiple dimensions.

- **Optimization:** For L2 regularized models, the objective function involves minimizing the sum of squared errors plus a constant times the square of the magnitude of the weights.

    - This makes the shape of the solution surface look like a bowl with one peak representing the minimum error value.

</details>

### [Answer Question] `Answer the question: Why do Transformers use Layer Normalization instead of Batch Normalization?`
- **Base:** P=1.00, R=0.33, F1=0.50, 45.27s (350 tok)
- **Fine-Tuned:** P=1.00, R=0.67, F1=0.80, 56.54s (334 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
Layer normalization is a technique used in neural network layers to normalize activations across different dimensions (channels) within each layer. It helps to stabilize training by ensuring that all neurons have similar scales during backpropagation.

Batch normalization, on the other hand, normalizes the inputs before passing them through the activation function. This approach can be beneficial for some models but may not always lead to stable or optimal performance due to its reliance on batch statistics which might vary significantly between mini-batches.

Transformers, being a type of deep learning model designed specifically for processing sequences of data, often require efficient computation and minimal memory usage. The choice between Layer Normalization and Batch Normalization depends on several factors:

1. **Efficiency**: In transformers, operations like matrix multiplications and softmax functions are common. Efficient implementations using techniques such as Matrix Multiplication Overviews help reduce computational complexity.
   
2. **Stability**: For stability reasons, especially when dealing with large-scale datasets where gradients can become unstable over time, Layer Normalization provides better control over the scale of activations compared to Batch Normalization.

3. **Scalability**: Transformer architectures typically involve multiple attention heads, making it crucial to ensure that computations remain scalable regardless of input size variations.

4. **Model Complexity**: Some researchers argue that adding another normalization layer at every transformation could introduce unnecessary complexity into the architecture without significant benefits.

5. **Specific Model Requirements**: Different transformer variants or configurations might benefit from one method more than the other depending on their specific requirements.

In summary, while both methods serve important purposes in modern machine learning, Layer Normalization offers advantages in terms of stability and efficiency particularly suited for the unique challenges faced by transformers. Therefore, many research papers and practical applications favor Layer Normalization in transformer

**Fine-Tuned QLoRA Tutor:**
Layer normalization is a technique that normalizes every layer's activations to have zero mean and unit variance across all dimensions (e.g., channels). This helps in stabilizing training by reducing internal covariate shift during gradient descent.

Batch normalization, on the other hand, normalizes each batch’s activations independently without considering the entire network architecture or individual layers' characteristics.

The choice between these two techniques depends on several factors:

1. **Stability**: Layer normalization can be more stable because it operates at the per-layer level rather than globally for the whole dataset. This makes it less sensitive to small variations in data distribution within batches but still benefits from global statistics like mean and variance.

2. **Computational Efficiency**: Layer normalization requires fewer multiplications compared to batch normalization since it only involves one operation per dimension (mean subtraction) instead of multiple operations per sample as with batch normalization.

3. **Flexibility**: Layer normalization allows different scaling parameters for each channel, which might not always be desirable if you want uniform scaling throughout your model.

4. **Training Speed**: In some cases, especially when dealing with very large models where computational efficiency matters significantly, using layer normalization could lead to faster convergence due to reduced dependency on batch size.

5. **Model Complexity**: The complexity introduced by layer normalization increases slightly over time as new layers are added to the network. However, this increase is usually negligible unless you're working with extremely deep networks.

In summary, while both methods aim to improve performance through normalization, they differ in their approach to achieving stability and efficiency. Layer normalization provides better control over how each layer contributes to overall normalization, making it suitable for certain architectures and optimization strategies.

</details>

### [Answer Question] `Answer the question: How does RMSNorm differ from standard Layer Normalization in modern LLMs?`
- **Base:** P=1.00, R=1.00, F1=1.00, 42.51s (350 tok)
- **Fine-Tuned:** P=1.00, R=0.75, F1=0.86, 60.08s (350 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
RMSNorm (Root Mean Square Norm) is a normalization technique that differs significantly from standard Layer Normalization in several ways when applied to large language models like those used in modern Large Language Models (LLMs). Here's how RMSNorm compares:

1. **Normalization Objective**:
   - Standard Layer Normalization aims to normalize each feature vector independently by subtracting its mean and dividing by its standard deviation.
   - RMSNorm also normalizes features but uses Root Mean Squared (RMS) instead of standard deviation.

2. **Mathematical Formulation**:
   - For standard Layer Normalization, the formula for normalized values \( y_i \) is given as:
     \[
     y_i = \frac{x_i - \mu}{\sigma}
     \]
     where \( x_i \) is the original value, \( \mu \) is the mean of all elements, and \( \sigma \) is the standard deviation.
   
   - For RMSNorm, it involves taking the square root of the average squared absolute values before applying the subtraction and division steps.

3. **Formula with RMS**:
   - The RMS norm can be expressed using the following equation:
     \[
     y_i = \sqrt{\frac{1}{N} \sum_{j=1}^N |x_j|^2}
     \]
     This means you first compute the sum of squares of all input values, then divide this sum by the number of inputs, take the square root of the result.

4. **Effect on Data Distribution**:
   - Standard Layer Normalization tends to push data towards zero or negative values because it divides by the standard deviation which might not always yield positive results.
   - RMSNorm

**Fine-Tuned QLoRA Tutor:**
RMSNorm (Root Mean Square Norm) is a normalization technique that has been introduced to address some of the limitations of traditional layer normalization methods used in neural network architectures like those commonly employed in large language models (LLMs). The primary difference between RMSNorm and standard Layer Normalization lies in how they handle negative values during the normalization process.

### Standard Layer Normalization:
Standard Layer Normalization involves dividing each element by its running mean and variance over time or across different layers within a model. This method can be sensitive to extreme values because it uses both positive and negative gradients when computing these statistics. As a result, this approach may lead to unstable training dynamics for certain types of data distributions, especially if there are significant outliers present.

### Root Mean Square Norm (RMSNorm):
In contrast, RMSNorm normalizes elements using their root-mean-square value instead of directly dividing them with the mean and variance. Mathematically speaking:

\[ \text{Normalized Value} = \frac{\text{Original Value}}{\sqrt{\sum_{i=1}^{n}{\left(\text{Original Value}\right)^2}}} \]

where \( n \) represents the number of samples contributing to the sum. By doing so, RMSNorm avoids division by zero issues caused by very small numbers due to underflow operations on numerical computations. It also ensures that all terms involved remain non-negative throughout the computation, which helps stabilize the learning process.

This makes RMSNorm particularly useful in scenarios where dealing with extremely high magnitudes or low magnitudes might cause instability in other normalization techniques such as Layer Normalization.

### Key Differences:
- **Handling Negative Values**: Standard Layer Normalization divides by the square root of the variance, leading to potential undefined results when

</details>

### [Generate Example] `Generate a worked example: Perform one forward and backward pass for a single linear neuron with Mean Squared Error (MSE) loss.`
- **Base:** P=1.00, R=1.00, F1=1.00, 43.3s (350 tok)
- **Fine-Tuned:** P=1.00, R=0.75, F1=0.86, 63.25s (350 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
To perform a forward and backward pass on a single linear neuron using the Mean Squared Error (MSE) loss function, follow these steps:

### Forward Pass

1. **Input Layer**: Assume you have input features \( x \). For simplicity, let's consider \( x = [x_1, x_2] \).

2. **Weight Matrix**: Let’s assume there is only one weight matrix \( W \) of size 2x1.

3. **Bias Term**: There is also a bias term \( b \), which can be either zero or included in the weights as part of the same vector.

4. **Activation Function**: The activation function used here is typically the identity function since it is a simple linear model without non-linearities.

5. **Forward Propagation**:
   - Compute the weighted sum of inputs plus the bias.
     \[
     z = W^T x + b
     \]
   - Apply the identity function to get the output.
     \[
     y = z
     \]

6. **Loss Calculation**:
   - Calculate the mean squared error between the predicted value \( y \) and the actual target value \( t \).
     \[
     L = \frac{1}{n} \sum_{i=1}^{n} (y_i - t)^2
     \]
   where \( n \) is the number of samples.

### Backward Pass

1. **Compute Gradients**:
   - Use the chain rule to compute the gradient of the loss with respect to each parameter.
   
2. **Backpropagation**:
   - Update the parameters based on their gradients calculated during backpropagation.

Let's go through

**Fine-Tuned QLoRA Tutor:**
### Single Linear Neuron

Consider the following simple neural network model:

\[ y = \sigma(w_1 x + b) \]

where:
- \( w_1 \) is the weight,
- \( x \) is the input feature,
- \( b \) is the bias term.

The sigmoid function used here is defined as:

\[ \sigma(z) = \frac{1}{1 + e^{-z}} \]

Given that we want to minimize the mean squared error (MSE), our goal will be to find the optimal weights (\(w\)) and biases (\(b\)) such that the MSE between predicted output and actual target values is minimized.

#### Forward Pass

**Input:** 
\(x\) - 2, \(y\) - 0.5 

**Step 1**: Compute the weighted sum of inputs plus bias.
\[ z = wx + b \]
Substituting in given parameters:
\[ z = 2w + b \]

**Step 2**: Apply the activation function on this value.
\[ h = \sigma(z) = \frac{1}{1 + e^{-(2w+b)}} \]

So after applying the sigmoid function, you get your prediction \(h\).

#### Backward Pass

To compute gradients needed for backpropagation, first calculate the derivative of the cost function with respect to each parameter.

Let's denote the total cost or loss by \(L\). The cost can be written using the MSE formula:
\[ L = \frac{1}{n} \sum_{i=1}^n (t_i - h)^2 \]

Where \( t_i \) represents the true label at index i.

Now let’s take

</details>

### [Generate Example] `Generate a worked example: Compute the Softmax probabilities and Cross-Entropy loss for logits [2.0, 1.0, 0.1] when class 0 is true.`
- **Base:** P=1.00, R=0.33, F1=0.50, 41.35s (350 tok)
- **Fine-Tuned:** P=1.00, R=0.33, F1=0.50, 69.31s (350 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
To compute the softmax probabilities and cross-entropy loss given logits \([2.0, 1.0, 0.1]\) where class 0 is considered to be true (i.e., \(p_0 = 1\), \(p_1 = p_2 = 0\)), follow these steps:

### Step 1: Compute the Logits

The input logits are already provided as:
\[ \text{logits} = [2.0, 1.0, 0.1] \]

### Step 2: Normalize the Logits Using Sigmoid Function

Since we need the output of each logit to represent a probability in the range from 0 to 1, we will use the sigmoid function on each element.

For each element \(x_i\) in the logits array:
\[ y_i = \frac{e^{x_i}}{\sum_{j=0}^3 e^{x_j}} \]
where \( x_0 = 2.0 \), \( x_1 = 1.0 \), \( x_2 = 0.1 \).

First, calculate the sum of exponentials:
\[ \sum_{j=0}^3 e^{x_j} = e^{2.0} + e^{1.0} + e^{0.1} \approx 7.389 + 2.719 + 1.459 = 11.667 \]

Now, normalize each element using the sigmoid function:
\[ y_0 = \frac{e^{2.0}}{11.667} \approx \frac{7.38

**Fine-Tuned QLoRA Tutor:**
To compute the softmax probabilities and cross-entropy loss given the logits \([2.0, 1.0, 0.1]\) where class \(0\) is considered as true (i.e., label = 0), follow these steps:

### Step 1: Compute the Logits to Probabilities

The formula for the logit of each class is:
\[ \text{logit}(c_i) = x_i - \ln(\sum_{j=0}^K e^{x_j}) \]

For our case with three classes (\(K = 3\)):
- Class 0: \(x_0 = 2.0\)
- Class 1: \(x_1 = 1.0\)
- Class 2: \(x_2 = 0.1\)

First, calculate the sum of exponentials:
\[ \sum_{j=0}^2 e^{x_j} = e^{2.0} + e^{1.0} + e^{0.1} \]
Using approximate values:
\[ e^{2.0} \approx 7.389 \]
\[ e^{1.0} \approx 2.718 \]
\[ e^{0.1} \approx 1.105 \]
So,
\[ \sum_{j=0}^2 e^{x_j} \approx 7.389 + 2.718 + 1.105 = 11.212 \]

Now, compute the logit scores:
- For class 0:
\[ \text{logit}_0 = 2.0 - \

</details>

### [Generate Example] `Generate a worked example: Compute the forward probability and Binary Cross-Entropy loss for a Sigmoid output neuron with logit z = 0.0 and target y = 1.0.`
- **Base:** P=0.00, R=0.00, F1=0.00, 41.32s (350 tok)
- **Fine-Tuned:** P=1.00, R=0.50, F1=0.67, 65.2s (350 tok)

<details><summary>Compare Full Responses</summary>

**Base Model:**
To compute the forward probability and Binary Cross-Entropy (BCE) loss for a sigmoid output neuron given `logit z = 0.0` and `target y = 1.0`, follow these steps:

### Step 1: Forward Probability Calculation

The forward probability in logistic regression is calculated using the sigmoid function to convert the linear combination of inputs into probabilities.

Given:
- Logit \(z = \ln\left(\frac{p}{1-p}\right)\)
- Target label \(y\) where \(y=1\) indicates that we want the predicted value to be high.
  
For this problem, let's assume our input features are represented by vector \(x = [x_1, x_2]\). The formula for the sigmoid activation can be written as:
\[ p(x; w) = \sigma(z) = \frac{1}{1 + e^{-z}} \]

where \(w\) represents weights or parameters learned during training.

Since you have provided only one logit \(z = 0.0\), it implies that your model has not yet been trained on any data points. Therefore, the forward probability will simply be:
\[ p(x; w) = \sigma(0.0) = \frac{1}{1 + e^{-(0.0)}} = \frac{1}{1 + e^{-0.0}} \approx \frac{1}{1+e^{-0.0}} \approx \frac{1}{1+0.368} \approx \frac{1}{1.368} \approx 0.734 \]

So, the forward probability at \(z = 0.0\) would

**Fine-Tuned QLoRA Tutor:**
### Forward Probability Calculation

Given:
- Logit \(z = 0.0\)
- Target \(y = 1.0\)

The sigmoid function is defined as:

\[ \sigma(z) = \frac{1}{1 + e^{-z}} \]

First, compute the sigmoid value at \(z = 0.0\):

\[ \sigma(0.0) = \frac{1}{1 + e^{-(0.0)}} \]
\[ \sigma(0.0) = \frac{1}{1 + e^0} \]
\[ \sigma(0.0) = \frac{1}{2} \]
\[ \sigma(0.0) = 0.5 \]

So, the forward probability (or predicted class) is:

\[ P(y=1 | x) = \sigma(0.0) = 0.5 \]

### Binary Cross-Entropy Loss Calculation

Binary cross-entropy loss is given by:

\[ L_{CE}(p, t) = -t \log(p) - (1-t) \log(1-p) \]

Where:
- \( p \) is the predicted probability.
- \( t \) is the true label.

Substitute \( p = 0.5 \) and \( t = 1 \):

\[ L_{CE}(0.5, 1) = -1 \cdot \log(0.5) - (1-1) \cdot \log(1-0.5) \]
\[ L_{CE}(0.5, 1) = -\log(0.5) - 0 \]
\[ L_{CE}(0.

</details>

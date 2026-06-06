# 📌 Transformer Model

> From-scratch PyTorch implementation of the full Transformer encoder-decoder following Vaswani et al. (2017), with no high-level library dependencies.


## 📖 Overview
 - Implements the complete Transformer encoder-decoder from the *Attention Is All You Need* paper (Vaswani et al., 2017) entirely in PyTorch, without Hugging Face or similar abstractions.
 - Every sub-component — sinusoidal positional encoding, scaled dot-product multi-head attention, position-wise feedforward, and autoregressive masking — is coded explicitly to expose each design decision, addressing the opacity of high-level frameworks.
 - Wraps the full model as a PyTorch Lightning `LightningModule`, enabling structured training with built-in logging, checkpointing, and automatic GPU routing.
 - Demonstrated on a toy English-to-Spanish translation task; the architecture is directly extensible to real-world NLP tasks such as machine translation, summarization, or text generation with a custom tokenizer and DataLoader.


## 🏢 Business Impact
Organizations deploying Transformer-based models frequently rely on black-box APIs that obscure failure modes and limit architectural control. A transparent, from-scratch implementation gives ML engineers direct access to every parameter — attention head count, layer depth, learning-rate warmup schedule — enabling precise debugging, domain adaptation, and performance tuning without dependency on commercial model providers. Teams can audit, extend, or integrate this codebase into production pipelines under clear licensing terms, and use it as a reproducible reference when validating that custom architectures behave as theoretically expected.


## 🚀 Features
✅ **Explicit Attention Mechanism:** Q, K, V projections and scaled dot-product attention are fully hand-coded, making attention weights directly inspectable across all heads.  
✅ **Autoregressive Masking:** Separate source padding masks and causal lower-triangular target masks prevent information leakage during decoder training.  
✅ **LR Warmup Scheduler:** Implements the original Noam schedule — learning rate increases linearly through warmup steps, then decays as the inverse square root of step count.  
✅ **Configurable Architecture:** Number of layers, attention heads, embedding dimension (`d_model`), and feedforward width (`d_ff`) are all tunable at instantiation; supports lightweight (1-layer, 4-head) through full-scale (6-layer, 8-head) configurations.  
✅ **PyTorch Lightning Integration:** Training, validation, checkpointing, and GPU routing are handled through `lt.LightningModule`, keeping training logic clean and reproducible.  
✅ **Sequence Generation:** Built-in `generate()` method performs autoregressive token decoding with early stopping on the EOS token for inference.  


## ⚙️ Tech Stack
| Technology              | Purpose                                                                           |
| ----------------------- | --------------------------------------------------------------------------------- |
| `Python`                | Primary implementation language                                                   |
| `PyTorch`               | Neural network modules, attention math, tensor operations, and training loop      |
| `PyTorch Lightning`     | LightningModule wrapping training, validation, optimizer, and LR scheduler        |
| `math`                  | Logarithm and exponential operations for sinusoidal positional encoding           |
| `typing`                | Type annotations for module method signatures                                     |
| `Jupyter Notebook`      | Interactive development and step-by-step demonstration environment                |


## 📂 Project Structure
<pre>
📦 Transformer Model — Encoder–Decoder Architecture in PyTorch
 ┣ 📂 imgs
 ┃ ┣ 📜 TM.png
 ┃ ┗ 📜 Original_Transformer_Arch.png
 ┣ 📜 Transformer_Model.ipynb
 ┣ 📜 LICENSE
 ┗ 📜 README.md
</pre>


## 🛠️ Installation

1️⃣ **Clone the Repository**
<pre>
git clone https://github.com/real-ahmed-moussa/trans-model.git
cd trans-model
</pre>

2️⃣ **Install Dependencies**
<pre>
pip install torch lightning
</pre>

3️⃣ **Open Notebook**
<pre>
jupyter notebook Transformer_Model.ipynb
</pre>


## 📂 Architecture Reference

### Original Transformer Architecture (Vaswani et al., 2017)

  ![Original Transformer Architecture](imgs/Original_Transformer_Arch.png)


## 📊 Results
 - **Task:** Sequence-to-sequence translation demonstration using a toy English-to-Spanish vocabulary.
 - **Training convergence:** Achieved train loss of **0.00105** and validation loss of **0.00104** after 150 epochs using the Noam LR warmup schedule.
 - **Translation accuracy:** Correctly decoded "i speak spanish" → **"yo hablo espanol"** using autoregressive generation.
 - **Model scale:** 184K trainable parameters at the demo configuration (d_model=64, 1 layer, 4 heads, d_ff=512); scales to the paper's full configuration (d_model=512, 6 layers, 8 heads) with no code changes.
 - **Stable training:** Xavier uniform initialization combined with LayerNorm after every sublayer produced consistent convergence without gradient clipping.


## References
Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS).*


## 📝 License
This project is shared for portfolio purposes only and may not be used for commercial purposes without permission.

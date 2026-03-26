# Specialist Diffusion Re-Implementation

A project made by:
- Angelo Trifelli
    - Email: trifelli.1920939@studenti.uniroma1.it

This project is a re-implementation of the **Specialist Diffusion** [1] fine-tuning framework in a resource-limited environment (free plan of Google Colab) tested also in combination with **LoRA** [2]

## Description

**Specialist Diffusion** [1] is a plug-and-play fine-tuning framework whose goal is to teach a pre-trained diffusion model a new unseen style from very few images (few-shot learning scenario). This paper proposed three main components for the fine-tuning process:

1. A custom data augmentation pipeline. This pipeline includes images augmentations and caption augmentations
2. The computation of a content loss
3. A sparse update of the timesteps

### Data Augmentation Pipeline

**Image Augmentations**

Heavy augmentations are skipped to avoid the ***augmentation leakage*** problem *i.e.* the transformation applied to the augmented data is memorized by the model and appears inside the generated samples, leading towards a generation of unnatural observations. For this reason, the implemented augmentations include horizontal/vertical flip, equalization, autocontrast and color inversion

**Text Prompt Augmentations**

Used to give multiple descriptions of the same image. This augmentation is performed in multiple steps:

1. **Caption Retrieval Augmentation**: the original caption is replaced with a new one that maintains the original semantic meaning. This process is performed by computing the cosine similarity, in the embedding space of the **CLIP text encoder**, between the original caption and the **LAION** dataset [3]. A random text is picked from the set of texts that passed the cosine similarity test with a score of at least **0.7**. Additionally, to the retrieved captions a **synonym augmentation** is performed by randomly replacing words with a synonym
2. **Doubled Augmentation**: to further reduce the ***augmentation leakage*** problem the caption is further extended by adding extra information representing the random augmentation applied to the image.

### Content Loss
Used to disentangle the knowledge of content, inherited from the pre-trained model, and the new style that needs to be learned.

First, we compute a cosine distance between the CLIP embeddings of the generated image $I^*$ (with the original text prompt $t$) and the CLIP embeddings of the input image $I$

$L_{content}(\theta) = D_{CLIP}(I^*, I)$

The final loss function is given as a weighted sum of the standard **Latent Diffusion Model (LDM)**  loss and the content loss

$L(\theta) = L_{LDM}(\theta) + \lambda_c \cdot L_{content}(\theta)$

$\lambda_c$ is a hyperparameter that can be used to control the importance of the content loss

### Sparse Timesteps Update

The authors of Specialist Diffusion hypothesised that during training we can train only a small part of the original training timesteps (only the $10\%$). This will significantly speed up the training process without introducing particular performance degradation.


### Role of LoRA

**LoRA (Low-Rank Adaptation)** [2] is a parameter efficient fine-tuning technique. This method exploits the hypothesis that weight updates have a low *"intrinsic rank"* i.e. changes can be represented with fewer parameters that the full weight matrix

Let $W\in\R^{d\times k}$ be pre-trained weight matrix, its update is represented with a low-rank decomposition:

$W + \Delta W = W + BA$             where $B\in\R^{d\times r}$, $A\in\R^{r\times k}$ and $r << \min(d, k)$

$W$ is frozen during training while $A$ and $B$ contain trainable parameters. Typically, $A$ is initialized with a random Gaussian initialization $A \sim \mathcal{N}(\mu,\,\sigma^{2})$ and $B$ is initialized with all zeros.

For this project LoRA has been tested in combination with the Specialist Diffusion framework to reduce the amount of trainable parameters and study the evolution of memory usage and computation time

[1] [Specialist Diffusion: Plug-and-Play Sample-Efficient Fine-Tuning of Text-to-Image Diffusion Models To Learn Any Unseen Style](10.1109/CVPR52729.2023.01371)

[2] [LoRA: Low-Rank Adaptation of Large Language Models](https://doi.org/10.48550/arXiv.2106.09685)

[3] [LAION](https://laion.ai/blog/laion-400-open-dataset/)
# PyTorch Foundations

##  Objective
This project builds a **strong foundation in PyTorch**, starting from simple tensor operations and gradually moving to building, training, and evaluating neural networks.  
It follows a step-by-step learning path from **beginner to intermediate**, covering the essentials of deep learning with PyTorch.

---

## Learning Phases

### Phase 1: Setup & Introduction
- Installed PyTorch and verified the setup.  
- Ran a simple script to create and print tensors.  

###  Phase 2: Tensors and Basic Operations
- Created different types of tensors (`zeros`, `ones`, random).  
- Performed arithmetic, reshaping, and indexing.  
- Learned about tensor attributes (shape, dtype, device).  

### Phase 3: Autograd and Computational Graphs
- Explored automatic differentiation using `requires_grad`.  
- Computed gradients with `.backward()`.  
- Understood how PyTorch builds computational graphs.  

###  Phase 4: Simple Neural Network (MLP)
- Built a basic **Multi-Layer Perceptron (MLP)** for MNIST classification.  
- Used `nn.Module`, activation functions, and loss functions.  
- Implemented a forward pass and observed the training loss.  

### Phase 5: Datasets and DataLoaders
- Used **torchvision datasets** (MNIST).  
- Created a `DataLoader` to handle mini-batches.  
- Learned how transforms are applied to images.  

### Phase 6: Training Loops & Optimization
- Implemented a **training loop** with forward + backward passes.  
- Tried different optimizers (SGD, Adam).  
- Observed loss reduction across epochs.  

###  Phase 7: Convolutional Neural Networks (CNNs)
- Built a simple CNN for MNIST digit classification.  
- Used convolution, pooling, and fully connected layers.  
- Improved accuracy compared to MLP.  

### Phase 8: Recurrent Neural Networks (RNNs)
- Implemented a basic RNN for sequence data.  
- Understood how RNNs process sequential inputs.  
- Explored training for text/sequence prediction tasks.  

---

##  Repository Structure

pytorch-foundation/
├── phase1_hello.py
├── phase2_tensors.py
├── phase3_autograd.py
├── phase4_mlp_mnist.py
├── phase5_custom_dataset.py
├── phase6_train_utils.py
├── phase7_cnn_cifar.py
├── phase8_lstm_char.py
└── README.md

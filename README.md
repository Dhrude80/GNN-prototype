# GNN-prototype
Simple Graph Neural Network for spatial transcriptomics reconstruction genes.
NOTE THIS IS ONLY A PROTOTYPE NOT THE FINAL PROJECT.

## Features 
- PyTorch
- Numpy indexing 
- Matplotlib plotting
- ScikitLearn Nearest Neighbors
- Smooth learning curve of model
- log plots and error comparisions

## Working
- Takes gene dataset (Visium_sge1 "Human Lymph Node" dataset used here) and filters most variable genes (2000 here). 
- Custom GNN model filters out top 200 genes and attempts to reconstruct them.
- Reconstruction is compared to original 2000 genes and errors are calculated and plotted to find out the anamolies.

## Future plans
- Planning to add custom GAT or VAE layers later if required.
- Train model more to reduce losses.
- Later add features according to requirements.

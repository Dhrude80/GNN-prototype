
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
import scanpy as sc
import numpy as np

Adata = sc.datasets.visium_sge(sample_id="V1_Human_Lymph_Node")
Adata.var_names_make_unique()
coordinates = Adata.obsm['spatial']
print(Adata)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

neighbors = NearestNeighbors(n_neighbors = 6, metric = 'euclidean')
neighbors.fit(coordinates)
a = neighbors.kneighbors_graph(coordinates, mode = 'connectivity').astype(np.float32)
Adj_m = torch.sparse_csr_tensor(crow_indices = torch.tensor(a.indptr),
                        col_indices = torch.tensor(a.indices),
                        values = torch.tensor(a.data), dtype=torch.float32,
                        size = a.shape)
Adj_m = Adj_m.to(device)

sc.pp.normalize_total(Adata, target_sum = 10e4)
sc.pp.log1p(Adata)
sc.pp.highly_variable_genes(Adata, n_top_genes = 2000)
print(Adata)
adata = Adata[:,Adata.var['highly_variable']].copy()
print(adata)



D_1D = torch.sum(Adj_m, dim = 1, keepdim = True).to_dense().squeeze() ** -0.5
abc = torch.where(torch.isinf(D_1D) | torch.isnan(D_1D), 0.0, D_1D)
indices = torch.arange(len(abc))
abcd = torch.stack([indices,indices])
D_inv = torch.sparse_coo_tensor(abcd, D_1D, size=Adj_m.shape).to_sparse_csr()
normalized_matrix = D_inv@Adj_m@D_inv

class Layer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(in_features,out_features))
        self.bias = nn.Parameter(torch.randn(out_features,))

    def forward(self,normal_matrix,H):
        learning_matrix = normal_matrix@H
        y = torch.relu((learning_matrix@self.weights)+self.bias)
        return y


class GNN(nn.Module):
    def __init__(self, input_initial, output_1, output_2, output_3, output_final, reconstructed):
        super().__init__()
        self.layer1 = Layer(input_initial,output_1)
        self.layer2 = Layer(output_1,output_2)
        self.layer3 = Layer(output_2,output_3)
        self.layeroutput = Layer(output_3,output_final)
        self.layerreconstructed = Layer(output_final, reconstructed)

    def forward(self,normal_matrix,H):
        layer1calcs = self.layer1(normal_matrix,H)
        layer2calcs = self.layer2(normal_matrix,layer1calcs)
        layer3calcs = self.layer3(normal_matrix,layer2calcs)
        self.layeroutputcalcs = self.layeroutput(normal_matrix,layer3calcs)
        self.layerreconstructedcalcs = self.layerreconstructed(normal_matrix,self.layeroutputcalcs)
        return self.layeroutputcalcs, self.layerreconstructedcalcs

model = GNN(2000,1400,800,400,200,2000)

model = model.to(device)
normalized_matrix = normalized_matrix.to(device)
counts = torch.tensor(adata.X.toarray(), dtype=torch.float32)

His = []
model.train()
loss_criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(),lr = 0.001)
for epoch in range(200):
    output, reconstructed_tensor = model(normalized_matrix, counts)
    loss = loss_criterion(reconstructed_tensor, counts)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"epoch {epoch}, {loss.item()}")
    His.append(loss.item())

plt.plot(His)
plt.show()
plt.yscale('log')
plt.plot(His)
plt.show()

model.eval()
torch.no_grad()
out1, out2 = model(normalized_matrix, counts)
defgh1 = torch.isfinite(out1[:,:])
print(defgh1.shape)
defgh2 = torch.isfinite(out2[:,:])
print(defgh2.shape)
predicted_matrix = torch.where(defgh2 == False, 0.0, out2)
Model_loss = (predicted_matrix - counts)**2
print(Model_loss.shape)

error_genes = (torch.sqrt(torch.mean(Model_loss, dim=1))).detach().cpu().numpy()
error_cells = (torch.sqrt(torch.mean(Model_loss, dim=0))).detach().cpu().numpy()
actualgenes = torch.mean(counts, dim=1).detach().cpu().numpy()
actualcells = torch.mean(counts, dim=0).detach().cpu().numpy()
predictedgenes = torch.mean(predicted_matrix, dim=1).detach().cpu().numpy()
predictedcells = torch.mean(predicted_matrix, dim=0).detach().cpu().numpy()
print(error_genes.shape, actualgenes.shape)
print(error_cells.shape, actualcells.shape)
print()
print("These comparisions are between actual counts (counts) and MSE of model from it (Model_loss):")
print(max(actualgenes), max(error_genes)), 
print(max(actualcells), max(error_cells)), 
print()

print("These comparisions are between actual counts (counts) and prediciton of model (predicted_matrix):")
print(max(actualgenes), max(predictedgenes))
print(max(actualcells), max(predictedcells))

plt.figure()
fig0, ax0 = plt.subplots(nrows = 2, ncols = 1)
ax0[0].set_title("Genes errors")
ax0[1].set_title("Cells errors")
fig0size = (12,6)
ax0[0].plot(error_genes)
ax0[1].plot(error_cells)
plt.tight_layout()

fig1, ax1 = plt.subplots(nrows=2, ncols=1)
fig1size = (12,6)
ax1[0].set_title("Genes errors")
ax1[1].set_title("Cells errors")
ax1[0].hist(error_genes)
ax1[1].hist(error_cells)
plt.tight_layout()
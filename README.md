# MNIST-VQ-VAE

图像如何编码成token?? 关键字: 码本.

经典模型：VQ-VAE

## VA-VAE训练

MNIST数据集，先对图像下卷积，压缩后的中间向量替换为距离最近的码本向量，再上卷积训练图像重建.

该过程会训练出码本向量，可以近似代表图像向量，码本下标自然也成为了离散编码.

```
class MNIST_VQVAE(torch.nn.Module):
    def __init__(self,codebook_size):
        super().__init__()
        self.encoder=torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=1,out_channels=16,kernel_size=4,stride=2,padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=16,out_channels=32,kernel_size=4,stride=2,padding=1),
            torch.nn.ReLU()
        ) # (B,C=32,H=7,W=7)
        self.codebook=torch.nn.Parameter(torch.randn(codebook_size,32)) # (CODEBOOK_SIZE,32)
        self.decoder=torch.nn.Sequential(
            torch.nn.ConvTranspose2d(32,16,kernel_size=4,stride=2,padding=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(16,1,kernel_size=4,stride=2,padding=1),
            torch.nn.Sigmoid()
        ) # (B,C=1,H=28,W=28)
    
    def encode(self,x):
        # 图像压缩
        ze=self.encoder(x) # ze=(B,C=32,H=7,W=7)
        # VQ-VAE量化
        ze_extended=ze.unsqueeze(1) # (B,1,C=32,H=7,W=7)
        codebook_extended=self.codebook.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) # (1,CODEBOOK_SIZE,C=32,H=1,W=1)
        dist=(ze_extended-codebook_extended)**2
        dist=dist.sum(dim=2)
        code_idx=dist.argmin(1) # 取最邻近codebook下标, shape=(B,H=7,W=7) 
        return ze,code_idx
    
    def forward(self,x): # x: (B,C=1,H=28,W=28)
        # 图像压缩&离散编码
        ze,code_idx=self.encode(x)
        # 离线编码转稠密码本向量
        zq=self.codebook[code_idx] # 取codebook的embedding, shape=(B,H=7,W=7,C=32)
        zq=zq.permute(0,3,1,2) # zq=(B,C=32,H=7,W=7)
        # 图像解压
        x_recon=self.decoder(ze+(zq-ze).detach()) # x_recon=(B,C=1,H=28,W=28)
        return x_recon,ze,zq
```

## 验证VQ模型

图像经过VQ预处理成离散ID表达，之后训练一个输入图像离散ID，返回图像分类的模型.

```
class MNISTClassifier(torch.nn.Module):
    def __init__(self,codebook_size):
        super().__init__()
        self.emb=torch.nn.Embedding(num_embeddings=codebook_size,embedding_dim=32)
        self.classify=torch.nn.Sequential(
            torch.nn.Linear(7*7*32,512),
            torch.nn.ReLU(),
            torch.nn.Linear(512,10),
        )

    def forward(self,x): # (B,H=7,W=7)
        z=self.emb(x) # (B,H,W,emb_dim=32)
        z=z.view(z.size(0),-1) # (B,H*W*emb_dim)
        return self.classify(z) # (B,logits=10)
```

该模型虽然输入是图像的离散ID（token化），但是预测分类准确率仍旧高达99.4%，说明VQ量化出来的图像ID能够代表图像内容.

```
test_dataset=datasets.MNIST(root='./data',train=False,download=True,transform=transforms.Compose([transforms.ToTensor(),]))
test_dataloader=torch.utils.data.DataLoader(test_dataset,batch_size=128,shuffle=True,collate_fn=tokenizer)

correct=0
total=0
for batch_idx,(batch_img_token,batch_label) in enumerate(train_dataloader):
    batch_img_token=batch_img_token.to(device)
    batch_label=batch_label.to(device)
    
    logits=classifier_model(batch_img_token)
    pred_label=torch.argmax(logits,dim=1)
    correct+=(pred_label==batch_label).sum()
    total+=len(batch_label)
print(f'total: {total}, correct: {correct}, acc: {correct/total:.4f}')
```

total: 60000, correct: 59640, acc: 0.9940
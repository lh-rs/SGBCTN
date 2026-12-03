import torch
from torch import nn
from torch.autograd import Variable
import torch.nn.functional as F
import torch
import torch.nn as nn


def paramsInit(net):
    if isinstance(net, nn.Conv2d):
        nn.init.xavier_uniform_(net.weight.data)
        nn.init.constant_(net.bias.data, 0.01)
    if isinstance(net, nn.Linear):
        nn.init.xavier_uniform_(net.weight.data)
        nn.init.constant_(net.bias.data, 0.01)

class Encoder(nn.Module):

    def __init__(self, input_size, output_size):
        super(Encoder, self).__init__()

        self.forward_pass1 = nn.Sequential(
            nn.Conv2d(input_size, output_size, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(output_size, output_size, kernel_size=3, padding=1),
            nn.GELU(),
            # nn.Conv2d(output_size, output_size, kernel_size=3, padding=1),
            # nn.GELU(),
            # nn.Conv2d(output_size, output_size, kernel_size=3, padding=1),
            # nn.GELU(),
        )
        
        paramsInit(self)

    def forward(self, x):
        F = self.forward_pass1(x)
        return F

class Feature(nn.Module):
    
    def __init__(self, input_size, output_size):
        super(Feature, self).__init__()
        self.forward_pass1 = nn.Sequential(
            nn.Conv2d(input_size, output_size, kernel_size=3, padding=1,groups=output_size),
            nn.GELU(),
            # nn.Conv2d(output_size, output_size, kernel_size=1, padding=0),
            nn.Conv2d(input_size, output_size, kernel_size=3, padding=1,groups=output_size),
            nn.GELU(),
            nn.Conv2d(output_size, output_size, kernel_size=1, padding=0),
            # nn.Conv2d(input_size, output_size, kernel_size=3, padding=1),
            # nn.GELU(),
            # nn.Sigmoid(),
            # nn.Tanh(),
            # nn.BatchNorm2d(output_size),
            # nn.Sigmoid(),
        )
        
        # self.forward_pass1 = nn.Sequential(
        #     nn.Conv2d(input_size, output_size, kernel_size=1, ),
        #     nn.GELU(),
        #     nn.Conv2d(output_size, output_size, kernel_size=1,),
        #     nn.GELU(),
        #     nn.Conv2d(output_size, output_size, kernel_size=1,),
        #     # nn.GELU()
        # )
        
        paramsInit(self)
    
    def forward(self, x):
        F = self.forward_pass1(x)
        # F=F.reshape([1,20,-1])
        # mean_a = torch.mean(F,dim=-1,keepdim=True)
        # std_a = torch.std(F,dim=-1,keepdim=True)
        # F = (F - mean_a) / std_a
        # # print(n1, torch.mean(n1), torch.std(n1))
        # F = F.reshape([1,20,x.shape[-2],x.shape[-1]])
        # F=torch.clamp(F,0.2,0.8)
        #
        # min_a = torch.min(F,dim=1,keepdim=True)[0]
        # max_a = torch.max(F,dim=1,keepdim=True)[0]
        # F = (F - min_a) / (max_a - min_a+1e-15)
        return F

class clNet(nn.Module):
    def __init__(self, input_size,output_size):
        super(clNet, self).__init__()
        # self.conv1 = nn.Sequential(
        #     nn.Conv2d(input_size, input_size, kernel_size=3,padding=2,dilation=2),
        #     nn.GELU(),
        #     nn.Conv2d(input_size, input_size, kernel_size=3, padding=1),
        #     nn.GELU(),
        #     nn.Conv2d(input_size, output_size, kernel_size=1),
        #     nn.Sigmoid()
        #     # nn.Softmax(1)
        # )

        self.conv1 = nn.Sequential(
            nn.Conv2d(input_size, input_size, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(input_size, input_size, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(input_size, input_size, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(input_size, output_size, kernel_size=1),
            nn.Sigmoid()
            # nn.Softmax(1)
        )

        # self.conv1 = nn.Sequential(
        #     nn.Conv2d(input_size, input_size, kernel_size=1,padding=0),
        #     nn.GELU(),
        #     nn.Conv2d(input_size, input_size, kernel_size=1),
        #     nn.GELU(),
        #     nn.Conv2d(input_size, output_size, kernel_size=1),
        #     nn.Sigmoid()
        #     # nn.Softmax(1)
        # )
        
        paramsInit(self)

    def forward(self, x):
        cov1 = self.conv1(x)
        return cov1


class Decoder(nn.Module):

    def __init__(self, output_size,input_size):
        super(Decoder, self).__init__()
        self.backward_pass2 = nn.Sequential(
            nn.ConvTranspose2d(output_size, output_size, kernel_size=3, padding=1),
            nn.LeakyReLU( ),
            nn.ConvTranspose2d(output_size, output_size, kernel_size=3, padding=1),
            nn.LeakyReLU( ),
            nn.ConvTranspose2d(output_size, output_size, kernel_size=3, padding=1),
            nn.LeakyReLU( ),
            nn.ConvTranspose2d(output_size, input_size, kernel_size=1),
            nn.Sigmoid()
        )

        # self.backward_pass2 = nn.Sequential(
        #     nn.ConvTranspose2d(output_size, output_size, kernel_size=5,dilation=1, padding=2,stride=2),
        #     nn.LeakyReLU(),
        #     nn.ConvTranspose2d(output_size, output_size, kernel_size=5,dilation=1,padding=2,stride=1),
        #     nn.LeakyReLU(),
        #     # nn.ConvTranspose2d(output_size, output_size, kernel_size=5,dilation=2,stride=2),
        #     # nn.LeakyReLU(),
        #     nn.ConvTranspose2d(output_size, input_size, kernel_size=5,dilation=1,padding=2,stride=1),
        #     nn.Sigmoid(),
        # )

    def forward(self, x):
        df2 = self.backward_pass2(x)
        return df2#, df3




# from fairseq.modules import GumbelVectorQuantizer, KmeansVectorQuantizer

class MCAE(nn.Module):
    def __init__(self, in_ch1, out_ch1, in_ch2, out_ch2):  # c, 20, c, 20
        super(MCAE, self).__init__()
        self.enc_x1 = Encoder(in_ch1, out_ch1)
        self.enc_x2 = Encoder(in_ch2, out_ch2)

        self.dec_x1 = Decoder(out_ch1,in_ch1)
        self.dec_x2 = Decoder(out_ch2, in_ch2)
        
        self.Feature=Feature(out_ch1, out_ch1)

        # self.dicts_num = 32
        # self.VQ = VQ(self.dicts_num, self.d_model, commitment_cost=0.25)
        # self.VQ = KmeansVectorQuantizer(out_ch1, self.dicts_num, 1,
        #                                 False, vq_dim=out_ch1, time_first=False)
        # self.VQ=GumbelVectorQuantizer(self.d_model,self.dicts_num,(0.9,0.91,0.999),1,
        #                                                  False,vq_dim=self.d_model,time_first=False)
        
        paramsInit(self)

    def forward(self, x1, x2):

        F1 = self.enc_x1(x1)
        # F2= self.enc_x2(x2)
        F2= self.enc_x1(x2)

        F1=self.Feature(F1)
        F2=self.Feature(F2)
        
        
        # F11=F1.reshape([-1,F1.shape[-1]*F1.shape[-2]]).permute([1,0])
        # results = self.VQ(F11.unsqueeze(-1),True)
        # vq_loss1=results["kmeans_loss"]
        # quantized=results["x"]
        # perplexity=results["code_perplexity"]
        # encodings=results["targets"]
        # F1 = quantized.reshape([F1.shape[-2],F1.shape[-1],-1,1]).permute([3,2,0,1])
        #
        # F22=F1.reshape([-1,F2.shape[-1]*F2.shape[-2]]).permute([1,0])
        # results = self.VQ(F22.unsqueeze(-1),True)
        # vq_loss2=results["kmeans_loss"]
        # quantized=results["x"]
        # perplexity=results["code_perplexity"]
        # encodings=results["targets"]
        # F2 = quantized.reshape([F2.shape[-2],F2.shape[-1],-1,1]).permute([3,2,0,1])
        # vq_loss=vq_loss1+vq_loss2
        # print(perplexity,vq_loss,)
        
        x1_recon = self.dec_x1(F1)
        x2_recon = self.dec_x2(F2)
        # x2_recon = self.dec_x1(F2)


        # x1_recon=nn.functional.interpolate(x1_recon,[x1.shape[-2],x1.shape[-1]],mode='bilinear')
        # x2_recon=nn.functional.interpolate(x2_recon,[x1.shape[-2],x1.shape[-1]],mode='bilinear')
        return F1, F2, x1_recon, x2_recon


if __name__ == '__main__':
    x = torch.randn(1,20,235,233)
    net = clNet(20,1)
    y= net(x)
    print(y.shape)
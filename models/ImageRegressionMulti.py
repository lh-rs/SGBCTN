
import torch
import torch.nn as nn

def paramsInit(net):
    if isinstance(net, nn.Conv2d):
        nn.init.xavier_uniform_(net.weight.data)
        nn.init.constant_(net.bias.data, 0.01)
    if isinstance(net, nn.Linear):
        nn.init.xavier_uniform_(net.weight.data)
        nn.init.constant_(net.bias.data, 0.01)
    # if isinstance(net, nn.Conv2d):
    #     nn.init.xavier_uniform_(net.weight.data)
    #     nn.init.constant_(net.bias.data, 0.0)
    # elif isinstance(net, nn.BatchNorm2d):
    #     net.weight.data.fill_(1)
    #     net.bias.data.zero_()
    # elif isinstance(net, nn.Linear):
    #     net.weight.data.normal_(0, 0.001)
    #     net.bias.data.zero_()


class ImageRegression(nn.Module):
    def __init__(self, node_count, in_fea_ch, out_fea_ch):
        super().__init__()
        self.node_count=node_count
        self.in_fea_ch=in_fea_ch
        self.out_fea_ch=out_fea_ch
        
        self.enc = nn.Sequential(
            nn.Linear(node_count*in_fea_ch,1024),
            nn.Tanh(),
            # nn.ReLU(),
            nn.Linear(1024,node_count*out_fea_ch),
            nn.Sigmoid(),
        )

        paramsInit(self)
    
    def forward(self, x):
        x1=torch.reshape(x,[-1])
        out = self.enc(x1)
        out = torch.reshape(out,[self.node_count,self.out_fea_ch])
        return  out

class ImageRegressionMulti(nn.Module):
    def __init__(self, node_count, in_fea_ch, out_fea_ch, multi=1):
        super().__init__()
        self.node_count = node_count
        self.in_fea_ch = in_fea_ch
        self.out_fea_ch = out_fea_ch
        self.multi = multi
        
        # 创建多个分支网络
        self.branches = nn.ModuleList()
        for i in range(multi):
            branch = nn.Sequential(
                nn.Linear(node_count * in_fea_ch, 1024),
                nn.Tanh(),
                # nn.ReLU(),
                # nn.Linear(512, 512),
                # nn.Tanh(),
                # nn.ReLU(),
                nn.Linear(1024, node_count * out_fea_ch),
                nn.Sigmoid(),
            )
            self.branches.append(branch)
        
        paramsInit(self)
    
    def forward(self, x):
        x1 = torch.reshape(x, [-1])
        outputs = []
        
        # 通过每个分支网络处理输入
        for branch in self.branches:
            out = branch(x1)
            out = torch.reshape(out, [self.node_count, self.out_fea_ch])
            outputs.append(out)
        
        return outputs


if __name__ == '__main__':

    x1 = torch.randn(1, 3, 235, 233)
    x2 = torch.randn(1, 3, 235, 233)
    print(x2.shape)


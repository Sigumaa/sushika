"""64×64の蒸留版を、写真1枚と判定スコア1個のONNXに変換する。"""
from pathlib import Path
import argparse
import torch
from sushi_cnn import load

class Wrapper(torch.nn.Module):
    def __init__(self,path):
        super().__init__()
        self.body,self.cut=load(path)

    def forward(self,image):
        x=image.float().permute(0,3,1,2)/255
        swapped=x.transpose(2,3)
        views=torch.cat([x,x.flip(3),swapped,swapped.flip(3)])
        return self.body(views).mean().reshape(1)-self.cut

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('weights',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    model=Wrapper(args.weights).eval()
    torch.onnx.export(model,(torch.zeros((1,64,64,3),dtype=torch.uint8),),
                      str(args.output),input_names=['image'],output_names=['margin'],
                      opset_version=17,dynamo=False)

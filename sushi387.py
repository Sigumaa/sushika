from torch import*
X=cat([X:=cat([X,X.mT]),X.flip(3)])
X-=X.mean((2,3),0<1)*.6
W=X.new([*b"18&o(oViF()hf3)9.']hpnephr*03on&@3S^_i:--Bfi)gV;1):0&e]h:eor$eJll%<%7(/'3&q3gpg()'2()s'*(%Eq'fo')00`n+fri%21'h)U3'o(ej(':9+nd1;9-rr'qf'"])
*W,k=(cat([W//9,W])%9-4).view(6,-1,1,3).split(6,1)
for k in[k]+W*4:X=group_norm(max_pool2d(conv2d(X,k),1+(X.size(3)>12)),1).mT;X*=sigmoid(X)
p=sum(X[:,:2])>1
from torch import*
X=cat([X,X.mT])
X=cat([X,X.flip(3)])
X-=X.mean((2,3),0<1)*.6
W=Tensor([*br")igo(o-8F(1/n;1r_pm/'fe'/9:q;ofga;c%.8*VVsn81&-3)1*qgem/*eo9UekTT^<^`(hp;g0;&'&(1p2(1Bp:(^=0pnop1qq7fCn98^2)p/1$;po(eA(p*rCf\)3rV99p0np"])
*W,k=(cat([W,W//9])%9-4).view(6,-1,1,3).split(6,1)
for k in[k]+W*4:X=group_norm(max_pool2d(conv2d(X,k),1+(X.size(3)>12)),1).mT;X*=X.sigmoid()
p=X[:,:2].sum()>1
from torch import*
*W,k=Tensor([c//i%9 for c in br"*p(U'dpq*-h(0=<oef^&('S9^dT)1':0(oB3oofK:0%-94s1eCUq(2;e0g82<^6d)rirf+&ohgfnh#80p()ph2pe8j&4rn<2d'1q;KsqoFr(22*'oqp:g*Tr8Frqg1';:*q('g242&5h&o9CfA;)o(p(1d'&cme\&lf&B&_/&'n'VZn82(;F(ff1(:(095i^1<02scs([o9;e1'f'%1;%ene'0']01pf](UQ)r13-C18h2(&1q][F*f13C2h1r[f0B2q)(^^oo+0(''i;)o2-'qooo2E<2hds,p3qNp8p1(s4'(ci_oi:+13*'%fBmhZNoo[T0)pJp01g&T'2:''B2eq&1)ToQ3)T1)p(:0n:DE1hQ'2:']Ro1&f\)B4'fh/*g1)D&(19psJ^+qgp$/':F*/K')p]M'hU)n;onT*80'amem'F)(p1Bnn&h:-`1C(B+)1)oro(C>F*^(lo5)'qg\e)4)124:32*h:q\+m10e:%s1"for i in(1,9)]).view(10,-1,1,3).split(10,1)
A=Tensor([*br"ZyYj|a[ZmjSRU>LLSHYOW\Y\X[^Y\U_a8cWT2XKZ[_UYY[[XWbeZB@{a^P;B[_Y[Za]Z\W4GH1CUKQVHYZVX[[SYMUU,2tf05YiJWOec`PW_c^<DI?]XX^Y4fud^jbeWcg^SWJl-TMGb0}22h0;P,m"]).view(-1,10,1,1)-80
X=cat([X,X.mT])
X=cat([X,X.flip(3)])
X=cat([X,X.flip(2)])
X-=X.mean((2,3),0<1)*.7
for k in[k]+W*2:
 X=max_pool2d(conv2d(X,k-4,None,1,(0,1)),1+(len(A)>5)).mT*A[0]/69+A[1]/21
 X*=X.sigmoid()
 A=A[2:]
p=(X*A).sum()>-3835
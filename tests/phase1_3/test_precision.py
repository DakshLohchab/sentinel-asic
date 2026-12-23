import torch
from sentinel.p13.precision import Quant,build,integer
from sentinel.p12.network import CNN

def test_affine():
    x=torch.tensor([-1.,0.3,13.,30.],requires_grad=True)
    q=Quant(0.1,0,255)
    y=q(x)
    torch.testing.assert_close(y,torch.tensor([0.,.3,13.,25.5]))
    y.sum().backward()
    torch.testing.assert_close(x.grad,torch.tensor([0.,1.,1.,0.]))

def test_integer_oracle():
    torch.manual_seed(4)
    x=torch.randn(4,1,63,32)
    net=CNN().eval()
    model,inp=build(net,[x],255)
    with torch.no_grad():
        z=model(inp(x))
        actual,bounds=integer(x,model,inp)
        assert len(bounds)==12 and all(abs(v)<=bound<2**31 for v,bound in bounds)
        torch.testing.assert_close(z,actual,atol=.01,rtol=0)

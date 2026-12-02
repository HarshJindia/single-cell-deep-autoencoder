"""A compact fully connected autoencoder implemented in NumPy."""

import numpy as np


class DenseAutoencoder:
    """Tanh hidden layers, linear bottleneck and reconstruction output.

    Four trainable affine layers: features → hidden → latent → hidden → features.
    Optimized with mini-batch Adam; input features should be standardized.
    """
    def __init__(self,n_features,hidden=32,latent=8,seed=42):
        if not 0<latent<hidden<n_features:raise ValueError('Expected 0 < latent < hidden < n_features')
        self.dims=(n_features,hidden,latent,hidden,n_features)
        self.rng=np.random.default_rng(seed)
        self.weights=[];self.biases=[]
        for fan_in,fan_out in zip(self.dims[:-1],self.dims[1:]):
            limit=np.sqrt(6/(fan_in+fan_out))
            self.weights.append(self.rng.uniform(-limit,limit,(fan_in,fan_out)))
            self.biases.append(np.zeros(fan_out))
        self.mw=[np.zeros_like(w) for w in self.weights]; self.vw=[np.zeros_like(w) for w in self.weights]
        self.mb=[np.zeros_like(b) for b in self.biases]; self.vb=[np.zeros_like(b) for b in self.biases]
        self.step=0

    def _check(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=self.dims[0] or not len(x) or not np.isfinite(x).all():
            raise ValueError('Expected finite sample-by-feature matrix')
        return x

    def forward(self,x):
        activations=[self._check(x)]
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            z=activations[-1]@w+b
            activations.append(np.tanh(z) if i in (0,2) else z)
        return activations

    def encode(self,x):return self.forward(x)[2]
    def reconstruct(self,x):return self.forward(x)[-1]

    def loss(self,x):
        x=self._check(x);return float(np.mean((self.reconstruct(x)-x)**2))

    def gradients(self,x):
        acts=self.forward(x);res=acts[-1]-acts[0]
        delta=2*res/res.size
        dw=[None]*4;db=[None]*4
        for i in reversed(range(4)):
            if i in (0,2):delta=delta*(1-acts[i+1]**2)
            dw[i]=acts[i].T@delta;db[i]=delta.sum(axis=0)
            delta=delta@self.weights[i].T
        return dw,db

    def _adam_step(self,grads,lr):
        self.step+=1;beta1=.9;beta2=.999
        for params,deriv,m,v in [(self.weights,grads[0],self.mw,self.vw),(self.biases,grads[1],self.mb,self.vb)]:
            for i in range(4):
                m[i]=beta1*m[i]+(1-beta1)*deriv[i];v[i]=beta2*v[i]+(1-beta2)*deriv[i]**2
                mhat=m[i]/(1-beta1**self.step);vhat=v[i]/(1-beta2**self.step)
                params[i]-=lr*mhat/(np.sqrt(vhat)+1e-8)

    def fit(self,x_train,x_val,epochs=200,batch_size=64,lr=.002,patience=20,min_delta=1e-5):
        x_train=self._check(x_train);x_val=self._check(x_val)
        if min(epochs,batch_size,patience)<1 or lr<=0:raise ValueError('Invalid optimizer settings')
        history=[];best=np.inf;bad=0;checkpoint=None
        for ep in range(1,epochs+1):
            order=self.rng.permutation(len(x_train))
            for start in range(0,len(order),batch_size):
                self._adam_step(self.gradients(x_train[order[start:start+batch_size]]),lr)
            tr=self.loss(x_train);va=self.loss(x_val);history.append({'epoch':ep,'train_mse':tr,'validation_mse':va})
            if va<best-min_delta:
                best=va;checkpoint=([w.copy() for w in self.weights],[b.copy() for b in self.biases],ep);bad=0
            else:bad+=1
            if bad>=patience:break
        self.weights,self.biases,self.best_epoch=checkpoint
        return history

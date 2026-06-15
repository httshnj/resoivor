import numpy as np
import matplotlib.pyplot as plt
from learn.functions import *
from learn.layers import *
from learn.gradient import *
from learn.optimizer import *
from collections import OrderedDict

class OneLayerNet:
    def __init__(self,input_size,output_size,weight_init_std):
        self.params={}
        self.params['w']=weight_init_std*np.random.randn(input_size,output_size)
        self.params['b']=np.zeros(output_size)

        self.layers=OrderedDict()
        self.layers['Affine']=Affine(self.params['w'],self.params['b'])
        #self.layers['Sigmoid']=Sigmoid()
        self.lastlayer=SoftmaxWithLoss()

    def reset(self,input_size,output_size,weight_init_std):
        self.params={}
        self.params['w']=weight_init_std*np.random.randn(input_size,output_size)
        self.params['b']=np.zeros(output_size)

        self.layers=OrderedDict()
        self.layers['Affine']=Affine(self.params['w'],self.params['b'])
        #self.layers['Sigmoid']=Sigmoid()
        self.lastlayer=SoftmaxWithLoss()

    def predict(self,x):
        for layer in self.layers.values():
            x=layer.forward(x)
        return x

    def loss(self,x,t):
        y=self.predict(x)
        return self.lastlayer.forward(y,t)

    def accuracy(self,x,t):
        y=self.predict(x)
        y=np.argmax(y,axis=1)
        if t.ndim!=1 : t=np.argmax(t,axis=1)

        accuracy = np.sum(y==t)/float(x.shape[0])
        return accuracy
    
    def recall(self, x, t, threshold=0.5):
        """
        再現率（Recall）を計算する。
        正常を0、異常を1（陽性）とする。
        """
        y = self.predict(x)
        
        # Softmaxの出力（確率）から、クラス1（異常）の確率を抽出
        # 2クラス分類（出力サイズが2）を想定
        if y.shape[1] == 2:
            y_pred = (y[:, 1] >= threshold).astype(int)
        else:
            # 出力サイズが1（Sigmoidを想定する場合など）の予備ロジック
            y_pred = (y.flatten() >= threshold).astype(int)

        # 教師データ t が one-hot 配列の場合は、正解クラスのインデックス（0か1）に変換
        if t.ndim != 1: 
            t_true = np.argmax(t, axis=1)
        else:
            t_true = t

        # 実際に異常（t_true == 1）であるインデックスを特定
        actual_positives = (t_true == 1)
        
        # 実際に異常であるデータの総数（分母）
        total_actual_positives = np.sum(actual_positives)
        
        if total_actual_positives == 0:
            return 0.0  # 評価データに異常波形が1つも含まれない場合の例外処理
        
        # 実際に異常なデータのうち、予測も異常（1）だった数（分子）
        true_positives = np.sum((y_pred == 1) & actual_positives)
        
        return true_positives / float(total_actual_positives)

    def numerical_gradient(self,x,t):
        #lambda関数は以下と等価
        #def loss_W(W):重みをもらい損失を返す
        #    return self.loss(x, t)
        loss_W=lambda W:self.loss(x,t)

        grads={}
        grads['w']=numerical_gradient(loss_W,self.params['w'])
        grads['b']=numerical_gradient(loss_W,self.params['b'])
        return grads

    def gradient(self,x,t):
        #forward
        self.loss(x,t)

        #backward
        dout=1
        dout=self.lastlayer.backward(dout)

        layers=list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dout=layer.backward(dout)
        
        #設定
        grads={}
        grads['w']=self.layers['Affine'].dW
        grads['b']=self.layers['Affine'].db

        return grads

def get_metrics(x_train, x_test, t_train, t_test, iters_num, batch_size, threshold=0.5):
    #netwaork initalize
    #shape[1]の場合、サンプリングデータ数
    input_size=x_train.shape[1]
    #教師データ配列が出力配列に等しい
    output_size=t_train.shape[1]
    weight_init_std=0.01

    network=OneLayerNet(input_size,output_size,weight_init_std)
    #勾配更新の方法選択
    optimizer=Adam()

    #training
    train_size=x_train.shape[0]
    iter_per_epoch=max(train_size/batch_size,1)

    train_loss_list=[]

    train_acc_list, test_acc_list = [], []
    train_recall_list, test_recall_list = [], []

    for i in range(iters_num):
        batch_mask=np.random.choice(train_size,batch_size,replace=False)
        x_batch=x_train[batch_mask]
        t_batch=t_train[batch_mask]

        grad=network.gradient(x_batch,t_batch)
        optimizer.update(network.params,grad)

        loss=network.loss(x_batch,t_batch)
        train_loss_list.append(loss)

        if i % iter_per_epoch==0:
            train_acc=network.accuracy(x_train,t_train)
            test_acc=network.accuracy(x_test,t_test)
            train_acc_list.append(train_acc)
            test_acc_list.append(test_acc)

            train_recall = network.recall(x_train, t_train, threshold)
            test_recall = network.recall(x_test, t_test, threshold)
            train_recall_list.append(train_recall)
            test_recall_list.append(test_recall)

    return train_acc_list,test_acc_list, train_recall_list, test_recall_list



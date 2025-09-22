x=6
ss=0.01
for i in range(1000) :
    slope = 2*x
    x = x - ss*slope
x = f"{x:.20f}"

import pandas as pd
import numpy as np

df = pd.read_csv("./advertising.csv")
# print(df.head())

def linear_regression (X, y, W, w0, iters=1000, ss=0.01) :
    N = len(y)
    rss_l = []
    for i in range(iters) :
        y_pred = np.dot(X, W)+w0
        rss = np.square(np.subtract(y, y_pred)).mean()
        rss_l.append(rss)
        w0_slope =  (-2*np.sum(y-y_pred))/N
        w_slope = (-(y-y_pred).dot(2*X))/N

        W = W - ss*w_slope
        w0 = w0 - ss*w0_slope
    return W, w0, rss_l

#data preparation
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X = scaler.fit_transform(df[["TV", "Radio", "Newspaper"]])
y = np.array(df['Sales'])
W = np.zeros(X.shape[1])
w0 = 0

W, w0, rss_l = linear_regression(X, y, W, w0)

# import seaborn as sns
# import matplotlib.pyplot as plt
# sns.lineplot(rss_l)
# plt.show()


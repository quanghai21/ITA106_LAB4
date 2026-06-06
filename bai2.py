import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

values = df["petal length (cm)"].values

size = int(np.ceil(np.sqrt(len(values))))

pixel_matrix = np.zeros(size * size)

pixel_matrix[:len(values)] = values

pixel_matrix = pixel_matrix.reshape(size, size)

plt.figure(figsize=(6, 6))

plt.imshow(pixel_matrix, cmap="viridis")

plt.colorbar()

plt.title("Pixel-based Visualization")

plt.show()
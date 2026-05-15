import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from skimage.transform import resize
from skimage import color
from tensorflow.keras import models
import numpy as np

filename = 'test.png'

# Ucitaj sliku
img_original = plt.imread('test.png')
img = color.rgb2gray(img_original)
img = resize(img, (28, 28))

img = 1 - img


# Prikazi sliku
plt.imshow(img, cmap='gray')
plt.title('model')
plt.show()

# Pripremi sliku - ulaz u mrezu
img = img.reshape(1, 28, 28, 1)
img = img.astype('float32')

# TODO: ucitaj izgradenu mrezu

model = models.load_model('best_model.keras')

# TODO: napravi predikciju za ucitanu sliku pomocu mreze

prediction = model.predict(img)

predicted_class = np.argmax(prediction)
confidence = np.max(prediction)

# TODO: ispis rezultat u terminal

print("Predviđena znamenka:", predicted_class)
print("Pouzdanost klasifikacije:", confidence)

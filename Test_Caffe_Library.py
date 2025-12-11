# import necessary libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# path to the Caffe prototxt file
prototxt = 'colorization_deploy_v2.prototxt'
# path to the Caffe pre-trained model
model = 'colorization_release_v2.caffemodel'
# path to a NumPy cluster center points file
points = 'pts_in_hull.npy'
# path to our input black & white image
bw_image = r"C:\Users\shubh\Downloads\Testing_Using_Caffe Library\Gray Image\girl.jpg"
# Rest of your code logic goes here
net = cv2.dnn.readNetFromCaffe(prototxt, model)
pts = np.load(points)

layer1 = net.getLayerId('class8_ab')
print(layer1)
layer2 = net.getLayerId('conv8_313_rh')
print(layer2)

# read the last 20 lines of colorization_deploy_v2.prototxt file
with open('colorization_deploy_v2.prototxt', 'r') as file:
    for line in (file.readlines() [-20:]):
        print(line)

pts = pts.transpose().reshape(2, 313, 1, 1)
net.getLayer(layer1).blobs = [pts.astype('float32')]
net.getLayer(layer2).blobs = [np.full([1, 313], 2.606, dtype = 'float32')]

# read image from the path
test_image = cv2.imread(bw_image)
# convert image into gray scale
test_image = cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY)
# convert image from gray scale to rgb format
test_image = cv2.cvtColor(test_image, cv2.COLOR_GRAY2RGB)
"""""
# check image using matplotlib
plt.imshow(test_image)
plt.rcParams['figure.figsize'] = [16, 9]
plt.title('Original Image')
plt.axis('off')
#plt.show()
"""

# normalise the image
normalised= test_image.astype("float32") / 255.0
# convert the image into LAB
lab_image = cv2.cvtColor(normalised, cv2.COLOR_RGB2LAB)
# resize the image
resized = cv2.resize(lab_image, (224, 224))

# extract the value of L for Lab image
L = cv2.split(resized)[0]
L -= 50

# set the input
net.setInput(cv2.dnn.blobFromImage(L))
# findi the values of a and b
ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
# resize
ab = cv2.resize(ab, (test_image.shape[1], test_image.shape[0]))

L = cv2.split(lab_image)[0]
# combining L, a, b
Lab_coloured = np.concatenate((L[:, :, np.newaxis], ab), axis = 2)
# check the Lab image
"""""
plt.imshow(Lab_coloured)
plt.rcParams['figure.figsize'] = [16, 9]
plt.title('Lab image')
plt.axis('off')
#plt.show()
"""""
# convert Lab image to RGB_colored
RGB_coloured = cv2.cvtColor(Lab_coloured, cv2.COLOR_LAB2RGB)

# limits the values in array
RGB_coloured = np.clip(RGB_coloured, 0, 1)
# change the pixel intensity back to [0,255]
RGB_coloured = (255 * RGB_coloured).astype('uint8')


# check the gray image
plt.subplot(1, 2, 1)
plt.imshow(test_image)
plt.rcParams['figure.figsize'] = [16, 9]
plt.title('Original Image')
plt.axis('off')
#plt.show()


# check the final coloured image
plt.subplot(1, 1, 1)
plt.imshow(RGB_coloured)
plt.rcParams['figure.figsize'] = [16, 9]
plt.title('Coloured Image')
plt.axis('off')
plt.show()

# converting RGB to BGR
RGB_BGR = cv2.cvtColor(RGB_coloured, cv2.COLOR_RGB2BGR)
# save the image in desired path
# cv2.imwrite('../'+bw_image, RGB_BGR)
cv2.imwrite('coloured_image.jpg', RGB_BGR)
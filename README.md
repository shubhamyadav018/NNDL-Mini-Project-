# 🖼️ Black and White Image Colourization

### *AI-Based Automatic Image Colorization Using OpenCV*

## 📌 **Overview**

This project demonstrates an AI-powered system that automatically converts **black & white images into color images** using a **pre-trained Caffe deep learning model** and the **OpenCV DNN module**.
The system predicts color channels (‘a’ and ‘b’) from the luminance channel (‘L’) in LAB color space to produce realistic colorizations.

---

## ✨ **Features**

* Automatic colorization of grayscale images
* Based on a pre-trained Caffe CNN model
* Realistic and natural colors
* Fast processing using OpenCV
* Simple and extendable Python implementation

---

## 📚 **Applications**

* Restoration of old photographs
* Historical media enhancement
* Digital archiving
* AI-assisted art generation
* Computer vision educational demonstrations

---

## 🧠 **How It Works**

### **Workflow**

1. **Image Input**
2. **Preprocessing Module**
3. **AI Colorization Module (Caffe Model + OpenCV DNN)**
4. **Post-Processing**
5. **Final Output Display**

A full workflow diagram is shown in the report (Page 12)


---

## 🛠️ **Requirements**

### **Software**

* Python 3.8+
* Libraries:

  * OpenCV
  * NumPy
  * Matplotlib

### **Hardware**

* 4 GB RAM (minimum)
* CPU / Optional GPU
* Storage: 1 GB free space

Reference: Pages 4–5


---

## 📦 **Installation**

```bash
pip install opencv-python numpy matplotlib
```

---

## ▶️ **Usage (Example Code)**

```python
import cv2
import numpy as np

# Load Caffe model
net = cv2.dnn.readNetFromCaffe('colorization_deploy_v2.prototxt',
                               'colorization_release_v2.caffemodel')

pts = np.load('pts_in_hull.npy')
class8 = net.getLayerId("class8_ab")
conv8 = net.getLayerId("conv8_313_rh")
net.getLayer(class8).blobs = [pts.transpose().reshape(2, 313, 1, 1)]
net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

# Load grayscale image
img = cv2.imread('input.jpg')
scaled = img.astype("float32") / 255.0
lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)
L = cv2.split(lab)[0]

# Resize input for network
net_input = cv2.dnn.blobFromImage(L, 1.0, (224, 224))
net.setInput(net_input)
ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
ab = cv2.resize(ab, (img.shape[1], img.shape[0]))

# Combine channels and convert to BGR
lab_out = np.concatenate((L[..., np.newaxis], ab), axis=2)
colorized = cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)
colorized = (colorized * 255).astype("uint8")

cv2.imwrite('output.jpg', colorized)
```

---

## 📸 **Sample Output Snapshots**

Snapshots from your project report:

* **Dog Image – Before & After** (Page 12)
* **Historical Image – Before & After** (Page 13)


---

## 📝 **Conclusion**

This project successfully demonstrates how CNN-based deep learning models can automate colorization of grayscale images with minimal user input. It is practical for **photo restoration, creativity tools**, and academic exploration of computer vision techniques.

---

## 📖 **References**

Retrieved from the project report’s reference section (Page 15):


1. Zhang et al., “Colorful Image Colorization,” ECCV 2016.
2. Deshpande et al., “Learning Large-Scale Automatic Image Colorization,” ICCV 2015.
3. Nazeri et al., “Image Colorization Using GANs,” arXiv 2018.



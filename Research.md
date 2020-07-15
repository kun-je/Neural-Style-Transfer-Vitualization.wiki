# Convolutional Neural Networks 12/07/20

## -> Introduction:
This is the research we did based on convolutional networks. This gives a basic introduction of how the layers work within the convolutional network. The next section will go into training the network to understand how weight works. 
Convolutional neural network is a part of deep learning which is used in many fields of techniques. Convolutional neural networks in particular is used in image processing. Image processing is the process of taking an input image and outputting/identifying out the class/object. We as human can do this process easily. We can look at an image of a dog and recognise it's a dog, we can look at an image of 3 and recognise its 3. 

## -> Going into biological background knowledge:
We are able to achieve those things due to something in our brain called the a visual cortex. The visual cortex has a small regions of cells which are sensitive to specific regions of image fields. [This can be shown in this video](https://www.youtube.com/watch?v=Cw5PKV9Rj3o). It showed that brain neuronal cells fired too certain patterns. For example some neutrons would fire when exposed to vertical lines, and some fire up to diagonal line and others to horizontal lines. Convolutional neural networks uses this fundamental idea, where we have a certain filter (pattern) and certain neutrons (just like in our brains) would fire up when a pattern is matched.

## -> From a top-down approach:
To understand easier were are going to be using a top-down approach. To visual the process think of an input and an output. We are given an input image and then the output is the computer identifying the given input image. For example if we put a dog into an the image processing the computer would output "dog". This is basic, however there is much more which in-between.
To dive in a bit deeper think we need to think about how a given input image is arranged. A image is made up of bits. Each bits has 256 combinations of bits to represent the given pixel. An image of 32 * 32 would have 1024 pixels representing it. These pixels are arranged as an array of numbers. With the array is the bit representation of each pixel.
The output is what the computer thinks the image is. 
The most important layer in a convolutional neural network is the first convolutional layer and the output. The layer consists of a group of neutrons. The first layer is given an input of input image. 
![Layers](https://miro.medium.com/max/2636/1*3fA77_mLNiJTSgZFhYnU0Q@2x.png)
Each neutrons in the layer is identifying a certain pattern. The neutrons is represent with a number 0 - 1. This number represents how much the input image activates the neutron. 0 being little and going to 1 meaning the image is resembling something a lot like the pattern. This is similar to the way virtual cortex is working. This activation of these neutrons are feed into to the next set of neutrons (2nd layer) which triggers the output. The output is the neutron which identifies the class/object.

### -> Detailed:
The process of neutron is to output a number. This number is from 0 - 1 which denotes how much the pattern resembles the given input (image)
This is done by a simple calculation. 
![1 neutron](https://miro.medium.com/max/1826/1*L9xLcwKhuZ2cuS8fF0ZjwA.png)
This figure above shows how the neutron makes this calculation. The neutron is given fed in an activation of all the neutrons in the previous layer. (Input image if it's the first layer). 
It combines this activation with weights to produce a number. Example is show below.
w_1 a_1+w_2 a_2+w_3 a_3
to produce a number. We put this number into a sigmoid calculation. The sigmoid function (calculation) allows things squeezes our number down between 0 - 1. We do this, as we only need to small scale to indicate how much the given activation/image resembles the pattern. 
This is done through out the layers until we get our given results.
The output is how much we think the activation from the previous layer resembles a classification of images.

# Gradient descent 
We have formed some sort of idea of how neural networks work. The way each activation of a neutrons is an input to another layer of neutrons, just as shown on figure one above. Each activation of neutrons from the previous layer is used as a input to each neutrons in the next layer this is combines with with the weights to produce an activation.
![Figure 3](https://dzone.com/storage/temp/5953103-artificialneuron.jpg)
As shown in figure 3 we would calculate the activation of the neutron with o(w1a1+w2a2+w3a3+...w6a6). The o(x) is a sigmoid futon to allow our number to range from 0-1. 
Each weight can be viewed as a pattern/filter we want to have. The process of learning is finding out what these weights and biases should be.   The key idea is to show the network a bunch of training data, along with labels on what the data should be. At first these weights and biases are completely random we would need to adjust them as we get more training data, and correspond the adjustments with the labels of the data.
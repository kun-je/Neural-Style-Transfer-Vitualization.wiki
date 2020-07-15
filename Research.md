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

# -> Gradient descent 
We have formed some sort of idea of how neural networks work. The way each activation of a neutrons is an input to another layer of neutrons, just as shown on figure one above. Each activation of neutrons from the previous layer is used as a input to each neutrons in the next layer this is combines with with the weights to produce an activation.
![Figure 3](https://dzone.com/storage/temp/5953103-artificialneuron.jpg)

As shown in figure 3 we would calculate the activation of the neutron with o(w1a1+w2a2+w3a3+...w6a6). The o(x) is a sigmoid futon to allow our number to range from 0-1. 
Each weight can be viewed as a pattern/filter we want to have. The process of learning is finding out what these weights and biases should be.   The key idea is to show the network a bunch of training data, along with labels on what the data should be. At first these weights and biases are completely random we would need to adjust them as we get more training data, and correspond the adjustments with the labels of the data.

A way to find out how much we need to adjust is by using the cost function:
![Figure 4](https://miro.medium.com/max/730/0*MdRLxfy4GbQlv97V.)

Before looking at the formula too much, we need to gain an understanding. The cost function is a way of finding out how to adjust the weights and bias. This is done by looking the last layer of the convolutional network and being the outputs which they give. This is calculated by taking the output value from the value we actually want. For example if we had 2 images we wanted to define; cat and dog. We input the first training data of an image of a cat. We then get this output for each Neutron: 0.2 for the first neutron indicating its a cat and 0.5 for the second neutron indicating it's a dog. Given that the algorithm does not know anything, we can see the output for the first training data is random [0.2, 0.5]. The cost function is then applied by taking the output value from its target value and square it such as: (1-0.2)^2+(0-0.5)^2. The 1/n denoted in the formula means we have loads of training and we need to average out the sum what each neutrons gives to the each of training data. 

A single training cost is defined as:

    cat1 |
    ======
    |0.2 |  = neuro_1: (1-0.2)^2
    ======
    |0.1 |  = neuro_2: (0-0.1)^2
    cat1 single cost = neuro_1 + neuro_2>

1/n denotes the average cost over 10,000 of our training example
    
    cat1 |dog2|dog3|cat4|cat5..cat/dogn
    ==============================
    |0.2 |0.3 |0.5 |0.6 |0.2 | j    = neuro_1: (1-0.2)^2+(1-0.3)^2+(1-0.5)^2+(1-0.6)^2+(1-0.2)^2+...(1-j) )
    ==============================
    |0.1 |0.3 |0.0 |0.8 |0.1 | j    = neuro_2: (0-0.1)^2+(0-0.3)^2+(0-0.0)^2+(0-0.8)^2+(0-0.1)^2+...(1-j) )

    (neuro_1 + neuro_2)*1/n or you can view this equation as:
    (cat1 single cost + dog2 single cost + dog3 single cost + cat4 single cost + cat5 single cost + cat/dogn single cost)1/n
    

The cost function returns one value. 
The higher the cost function indicates we are far off the actually prediction of the label. In other words completely bad. A low cost function indicates we are heading towards the minimum value. 
Therefore we want to find the minimum value. To find the minimum value we would have to use the derivative. Since we want the minimum value we have to look a negative gradient. 
For example such function such as f(x)=2x^2-24x would provide the derivative of f'(x) = 4x-24. Here 4x-12 = 0; 4x=24; x= 6 f'(6) = 4*3-12; f'(6) = 12 indicating we have a negative gradient. However our cost function is more complex than that, to find the minimum point. Therefore we need to input certain numbers (our weights and bias into the derivative of the cost function) to make estimations of what the minimum is. We are looking for a negative gradient of this cost function; where by were looking at all of this input which would produce a negative gradient. This would indicate how you need to change all of these weights and bias to efficiently decrease the cost. 
For example we are looking at:
* c(w0, w1, w2, w3,...wn) = x
* we want to make x smaller we do that by providing the derivative of the cost function
* the derivative is c'(w0,w1,w2,w3,...wn)
* we want c'(w0,w1,w2,w3,...wn) = positive x; a positive number indicates where the function is decreasing => this is where the gradient is negative
* Examples of increasing and decreasing functions:
![Figure 5](https://www.math24.net/wp-content/uploads/2019/04/increasing-function-definition.svg)
Here the function is increasing, indicating the direction of steepest decent => negative gradient
* we put our weight in the derivative of the cost function which leads to a positive. c'(w0,w1,w2,w3,...wn) = negative,
A negative indicates the function therefore it's a positive gradient. A simple example of a decreasing function can be shown below:
![Figure 6](https://www.math24.net/wp-content/uploads/2019/04/decreasing-functions-definition.svg)
 Taking the negative of the gradient gives decreases the function most quickly and changes the inputs; or we can adjust shift the inputs right to move towards negative gradient. 
* we adjust the weights with the new inputs this provides a negative gradient c'(w0,w1,w2,w3,...wn) = positive. However we are not at the minimum point yet, so we shift our input left until we converge to a local minimum
This is the idea of gradient descent: 

`Gradient descent is a first-order iterative optimization algorithm for finding a local minimum of a differentiable function. To find a local minimum of a function using gradient descent, we take steps proportional to the negative of the gradient of the function at the current point.`
## -> Backpropagation
Backpropogation is an algorithm for computing the gradient. The size of each input in the cost function tells you how sensitive the cost function is to each weight and bias. For example when we compute a negative gradient 
where w0 = 0.2; w2=3.23
c'(w0+w2...wn) = 2.3 the way you would interpret that is that the cost of w2 is 32x more sensitive than than w0. The way you interpret that is if you where to adjust w2 to preferably left (as where heading towards the minimum point). This cost is 32x times more sensitive to w2. 
As the cost function involves averaging a certain cost per example is over 10,000 of training data. **The way we adjust the weights and bias for a single gradient step also depends on every single example.** The weights and bias should we choose to change should be protionate to how far we are away from our target value. 
When adjusting inputs we can change the 
1. activations value proportional to weights
2. bias
3. weights value proportional to activations
We propagate backwards, by considering all the nudges you want in the last layer. Then once you have those you can recursively apply the relevant weights and bias on the previous layers.
[Video explaining ](https://youtu.be/Ilg3gGewQ5U?t=220)
The cost function calculates the average cost for all our training data. This may take a long time to compute the each single cost of the training data, average it then apply adjustment corresponding to the gradient. We then apply the nudges to the previous layer based on what the adjust made in the output layer. This all seems tedious. This is why we put our training data into mini batches. We then backpropgate but instead applying these on mini batches. Our network would then begin to converge to a local minimum.

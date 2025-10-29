import cv2
from random import  randrange
#opencv(open source computer vision library) : is a open source library that used for training your ai models
#Load some pre- trained data  on face frontals from opencv (haar cascade algorithm )
trained_face_data=cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

#choose an image to detect faces in
img= cv2.imread('captain_jack_sparrow.png')

#must convert into grayscale
grayscaled_img=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

#detect faces: returns face coordinates for making rectangle around it
face_coordinates= trained_face_data.detectMultiScale(grayscaled_img)

#draw rectangles around  the face (basically all faces inside the list , so all can detect by for loop)
#x->upper left hand coordinate on x-axis :   y-> bottom right hand coordinate on y-axis 
#from these two coorndinate we add these with width and height to draw boundaries around faces
for(x,y,w,h) in face_coordinates:
    cv2.rectangle(img,  (x,y),  (x+w,y+h), (randrange(128,256),randrange(128,256),randrange(128,256)),10 )


cv2.imshow('Ak face detector ',img)
cv2.waitKey()



print("code completed")
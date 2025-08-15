nvcc -std=c++17 -c SceneNode.cc -o SceneNode.o
nvcc -std=c++17 -c Renderer.cc -o Renderer.o
nvcc -std=c++17  main.cu SceneNode.o Renderer.o -o main.out

#ifndef CNN_H
#define CNN_H

#include <iostream>
#include <assert.h>
#include <fstream>
#include <tensorflow/c/c_api.h>
#include <tensorflow/c/c_api_experimental.h>

class Cnn
{
    private:
    TF_Graph *graph;
    TF_Session *session;
    TF_Output tfinput;
	TF_Output tfoutput;
    TF_Buffer *buf;

    void DeleteGraph(TF_Graph *graph);
    TF_Graph *loadGraph(const char *file);

    static void Deallocator(void* data, size_t length, void* arg) {}//free(data);
	static void free_buffer(void* data, size_t length) {free(data);}

    public:
    Cnn(const char* file, const char* input_op_name, const char* output_op_name);
    void* Run(void* inp_buff, int64_t *inp_shape, int dims);
};
#endif

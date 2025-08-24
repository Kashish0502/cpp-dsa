#include "cnn.h"
using namespace std;
void Cnn::DeleteGraph(TF_Graph *graph)
{
    if (graph != nullptr)
    {
        TF_DeleteGraph(graph);
    }
}

TF_Graph *Cnn::loadGraph(const char *file)
{
    std::ifstream f(file, std::ios::binary);
    if (f.fail() || !f.is_open())
    {
        f.close();
        return nullptr;
    }

    if (f.seekg(0, std::ios::end).fail())
    {
        f.close();
        return nullptr;
    }
    auto fsize = f.tellg();
    if (f.seekg(0, std::ios::beg).fail())
    {
        f.close();
        return nullptr;
    }

    if (fsize <= 0)
    {
        f.close();
        return nullptr;
    }

    auto data = static_cast<char *>(std::malloc(fsize));
    if (f.read(data, fsize).fail())
    {
        f.close();
        return nullptr;
    }

    this->buf = TF_NewBuffer();
    buf->data = data;
    buf->length = fsize;
    buf->data_deallocator = this->free_buffer;

    TF_Graph *graph = TF_NewGraph();
    TF_Status *status = TF_NewStatus();
    TF_ImportGraphDefOptions *opts = TF_NewImportGraphDefOptions();
    TF_GraphImportGraphDef(graph, buf, opts, status);
    TF_DeleteImportGraphDefOptions(opts);
    TF_DeleteBuffer(buf);

    if (TF_GetCode(status) != TF_OK)
    {
        std::cout << "ERROR: Unable to import graph " << TF_Message(status) << std::endl;
        this->DeleteGraph(graph);
        f.close();
        return nullptr;
    }
    f.close();
    return graph;
}

Cnn::Cnn(const char *file, const char *input_op_name, const char *output_op_name)
{
    this->graph = loadGraph(file);
    assert(this->graph != nullptr);
    this->tfinput = {TF_GraphOperationByName(this->graph, input_op_name), 0};
    this->tfoutput = {TF_GraphOperationByName(this->graph, output_op_name), 0};

    fprintf(stdout, "Running session...\n");
    TF_SessionOptions *sess_opts = TF_NewSessionOptions();
    TF_Status *status = TF_NewStatus();
    TF_EnableXLACompilation(sess_opts, false);

    this->session = TF_NewSession(this->graph, sess_opts, status);
    assert(TF_GetCode(status) == TF_OK);

    TF_DeleteStatus(status);
    TF_DeleteSessionOptions(sess_opts);
}



void* Cnn::Run(void* inp_buff, int64_t *inp_shape, int dims)
{
  // cout<<"1"<<endl;
    int num_bytes_in = 1;
    for(int i=0; i<dims; i++) num_bytes_in *= inp_shape[i];
    num_bytes_in *= sizeof(float);

      // cout<<"2"<<endl;
      // cout<<"inp_shape"<<&inp_shape<<" "<<dims<<" "<<&inp_buff<<endl;
    TF_Tensor* inptensor = TF_NewTensor(TF_FLOAT, inp_shape, dims, inp_buff, num_bytes_in, &this->Deallocator, 0);

    TF_Tensor* outtensor = nullptr;
    // cout<<"2222"<<endl;
    auto status = TF_NewStatus();

      // cout<<"3"<<endl;

    TF_SessionRun(this->session, nullptr,
        &this->tfinput,
        &inptensor, 1,
        &this->tfoutput,
        &outtensor, 1,
        nullptr, 0, nullptr, status);

          // cout<<"4"<<endl;

    if (TF_GetCode(status) != TF_OK)
    {
        std::cout << "ERROR: Inference failed " << TF_Message(status) << std::endl;
        exit(1);
    }

      // cout<<"5"<<endl;
    TF_DeleteStatus(status);
      // cout<<"6"<<endl;
    return reinterpret_cast<void*>(TF_TensorData(outtensor));
}

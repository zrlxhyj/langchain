import numpy as np

def get_dot(vec_a,vec_b):
    if len(vec_a)!=len(vec_b):
        raise ValueError("必须维度相同")
    dot_sum=0
    for i,j in zip(vec_a,vec_b):
        dot_sum+=i*j
    return dot_sum

def get_norm(vec):
    norm_square=0
    for i in vec:
        norm_square+=i*i

    return np.sqrt(norm_square)

def consine_similarity(vec_a,vec_b):
    return get_dot(vec_a,vec_b)/(get_norm(vec_a)*get_norm(vec_b))

if __name__=="__main__":
    print(consine_similarity([1,2,3],[3,4,5]))
import torch

word = open('names.txt').read().splitlines()
print(word[:5])
print(len(word))
print(min(len(w) for w in word))
print(max(len(w) for w in word))

# build a bigram model

"""
dict_ = {}
for w in word:
    w = ['<S>'] + list(w) + ['<E>']
    # w =    ['1', '2', '3', '4', '5']
    # w[1:] =['2', '3', '4', '5']
    # zip(w, w[1:]) = [('1', '2'), ('2', '3'), ('3', '4'), ('4', '5')]
    for a, b in zip(w, w[1:]):
        dict_[a, b] = dict_.get((a, b), 0) + 1
print(sorted(dict_.items(), key=lambda kv:kv[1]))
"""
N =torch.zeros((27,27), dtype=torch.int32)

# chars = ['a', 'b', 'c', ..., 'z']
chars = sorted(list(set(''.join(word))))

# stoi = {'a':1, 'b':2, 'c':3, ...}
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0

# itos = {0:'.', 1:'a', 2:'b', 3:'c', ...}
itos = {i:s for s,i in stoi.items()}
for w in word:
    w = ['.'] + list(w) + ['.']
    # w =    ['1', '2', '3', '4', '5']
    # w[1:] =['2', '3', '4', '5']
    # zip(w, w[1:]) = [('1', '2'), ('2', '3'), ('3', '4'), ('4', '5')]
    for a, b in zip(w, w[1:]):
        ix = stoi[a]
        iy = stoi[b]    
        N[ix, iy] += 1

# probability matrix
P = (N + 1).float()
P /= P.sum(1, keepdim=True)
# sample from the distribution
g= torch.Generator().manual_seed(2147483647)
predicted_name = ''
for i in range(5):
    out = []
    ix = 0 # Luôn reset về dấu '.' khi bắt đầu tên mới
    while True:
        p = P[ix] # Lấy hàng tương ứng với ký tự hiện tại   
        
        # Sử dụng torch.multinomial để chọn ngẫu nhiên một ký tự tiếp theo dựa trên phân phối xác suất p
        ix = torch.multinomial(p, num_samples=1, generator=g).item()
        if ix == 0: # Nếu bốc trúng dấu '.' thì dừng tên này
            break
        out.append(itos[ix])
    
    # Ghép các ký tự lại và in ra tên hoàn chỉnh
    print(''.join(out)) 

# 
for w in word[:3]:
    w = ['.'] + list(w) + ['.']
    for a, b in zip(w, w[1:]):
        ix = stoi[a]
        iy = stoi[b]    



"""
    Bởi vì đây là Bigram nên xác suất từ tiếp theo sẽ phụ thuộc vào từ hiện tại (từ tiếp theo được chọn dựa trên phân phối xác suất P)
    likelihood =  P("andrejq") = P(a|.) * P(n|a) * P(d|n) * P(r|d) * P(e|r) * P(j|e) * P(q|j) * P(.|q)
    Log-likelihood = log(likelihood)
                   = log(P("andrejq"))
                   = log(P(a|.)) + log(P(n|a)) + log(P(d|n)) + log(P(r|d)) + log(P(e|r)) + log(P(j|e)) + log(P(q|j)) + log(P(.|q))  
    Ý tưởng tại sao lại dùng log-likelihood thay vì likelihood:
    1. Mục đich là kiểm tra xem tên "andrejq" có hợp lý hay không dựa trên mô hình Bigram đã xây dựng,
       bằng cách tính toán xác suất của chuỗi "andrejq" 
    2. Khi tính toán likelihood, chúng ta sẽ nhân nhiều xác suất nhỏ với nhau (ví dụ: P(a|.) * P(n|a) * ...),
       điều này có thể dẫn đến vấn đề underflow (giá trị rất nhỏ) khi nhân nhiều số nhỏ với nhau, vì vậy chúng ta sử dụng log-likelihood để tránh vấn đề này.    

    *** Nếu không có hàm Log để tính ra một con số Loss "đẹp" và "ổn định", bạn sẽ không có cái thước
        để dạy cho Mạng thần kinh học tập.
"""
log_likelihood = 0.0
n = 0
words = ["andrejq"]
for w in words:
#for w in ["andrejq"]:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    prob = P[ix1, ix2]
    logprob = torch.log(prob)
    log_likelihood += logprob
    n += 1
    print(f'{ch1}{ch2}: {prob:.4f} {logprob:.4f}')

print(f'{log_likelihood=}')
nll = -log_likelihood
print(f'{nll=}')
print(f'{nll/n}')

import torch.nn.functional as F

# create the training set of bigrams (x,y)
xs, ys = [], []

for w in words[:1]:  # "andrejq"
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    print(ch1, ch2)
    xs.append(ix1)
    ys.append(ix2)
    
xs = torch.tensor(xs) # shape = (1, 8) = (batch_size, sequence_length)
print(xs)
print([itos[x.item()] for x in xs]) 
ys = torch.tensor(ys)

# xenc[0, 0, :] = [0, 1, 0, 0, ..., 0] # one-hot encoding of 'a'
xenc = F.one_hot(xs, num_classes=27).float() # shape = (8, 27)

print(xenc)
print(xenc.shape)

W = torch.randn((27, 27)) # weight matrix of the model
print(W)

# xen = [0,1,0] @ W = [w1, w2, w3] = w2 
logits = xenc @ W # shape = (1, 8, 27)
print(logits)
print(logits.shape)


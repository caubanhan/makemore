#include <vector>
#include <unordered_map>
#include <queue>
using namespace std;
vector<int> topKFrequent(vector<int>& nums, int k) {
    unordered_map<int,int> mp;

    // đếm tần suất
    for (int num : nums){
        mp[num]++;
    }

    priority_queue<pair<int,int>, vector<pair<int,int>>, greater<pair<int,int>>> pq;
    for (auto &m : mp) {
        pq.push({m.first, m.second});
        if (pq.size() > k) pq.pop();
    }   
    vector<int> res;
    while (!pq.empty()) {
        auto &k =  pq.top();
        res.push_back(k.first);
        pq.pop();
    }
    return res;
}
int main() {
    vector<int> nums = {1,1,1,2,2,3};
    int k = 2;
    vector<int> res = topKFrequent(nums, k);
    for (int num : res) {
        printf("%d ", num);
    }
    return 0;
}
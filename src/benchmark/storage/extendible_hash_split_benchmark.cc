#include<iostream>
#include<cstddef>
#include<stdexcept>
#include<vector>


#include<utility>
#include "storage/index/dram/extendible_hash.h"
#include "storage/index/utils/hash.h"

constexpr std::size_t kInitialCapacity = 16;

constexpr std::size_t kSlots = Block::kNumSlot;
struct Dataset{
    std::vector<Key_t> keys;
    Key_t trigger_key;
};
std::vector<Key_t> CollectKeys(
    std::size_t remainder,
    std::size_t count
){
    std::vector<Key_t> keys;
    keys.reserve(count);

    for(Key_t  key=1;key<100000&&keys.size()<count;++key){
        const auto key_hash = h(&key,sizeof(key));

        if(key_hash%(2*kInitialCapacity)==remainder){
            keys.push_back(key);
        }

    }

    if(keys.size()<count){
        throw std::runtime_error("No enough matching keys");
    }


    return keys;
}


Dataset PrepareDataset(){
    auto left = CollectKeys(0,kSlots/2 +1);
    auto right = CollectKeys(kInitialCapacity,kSlots- kSlots/2);


    Dataset dataset;

    dataset.trigger_key = left.back();
    left.pop_back();
    dataset.keys = std::move(left);

    dataset.keys.insert(
        dataset.keys.end(),
        right.begin(),
        right.end()
    );


    return dataset;
}


// int main(){
//     BaseKVConfig config{
//         0,{{"initial_capacity",16}}
//     };

//     ExtendibleHash hash(config);


//     Key_t   key = 123;
//     Value_t value = 456;


//     hash.Put(key,value,0);

//     Value_t retrieved = 0;
//     hash.Get(key,retrieved,0);


//     if(retrieved!=value){
//         std::cerr<<"Smoke test failed"<<retrieved<<'\n';
//         return 1;
//     }



//     std::cout << "Smoke test passed\n";
//     std::cout << "Retrieved value: " << retrieved << '\n';

//     return 0;
// }


// int main() {
//     auto left = CollectKeys(0, 9);
//     auto right = CollectKeys(16, 8);

//     std::cout << "Group A:\n";

//     for (Key_t key : left) {
//         const auto key_hash = h(&key, sizeof(key));

//         std::cout << "Key: " << key
//                   << ", Hash % 16: " << key_hash % 16
//                   << ", Hash % 32: " << key_hash % 32
//                   << '\n';
//     }

//     std::cout << "Group B:\n";

//     for (Key_t key : right) {
//         const auto key_hash = h(&key, sizeof(key));

//         std::cout << "Key: " << key
//                   << ", Hash % 16: " << key_hash % 16
//                   << ", Hash % 32: " << key_hash % 32
//                   << '\n';
//     }

//     return 0;
// }




int main() {
    Dataset dataset = PrepareDataset();

    std::cout << "Block slots: " << kSlots << '\n';

    std::cout << "Dataset size: "
              << dataset.keys.size() << '\n';

    for (Key_t key : dataset.keys) {
        const auto key_hash = h(&key, sizeof(key));

        std::cout << "Key: " << key
                  << ", Hash % 16: " << key_hash % 16
                  << ", Hash % 32: " << key_hash % 32
                  << '\n';
    }

    const auto trigger_hash = h(
        &dataset.trigger_key,
        sizeof(dataset.trigger_key));

    std::cout << "Trigger key: "
              << dataset.trigger_key << '\n';

    std::cout << "Trigger hash % 32: "
              << trigger_hash % 32 << '\n';

    return 0;
}
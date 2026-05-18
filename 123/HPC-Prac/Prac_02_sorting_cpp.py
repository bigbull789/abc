# -*- coding: utf-8 -*-
"""
Practical: Write a program to implement Parallel Bubble Sort and Merge sort using OpenMP. Use
existing algorithms and measure the performance of sequential and parallel algorithms.
"""

# Commented out IPython magic to ensure Python compatibility.
# %%writefile sort.cpp
# #include <iostream>
# #include <vector>
# #include <chrono>
# #include <omp.h>
# 
# using namespace std;
# using namespace chrono;
# 
# void sequentialBubble(vector<int>& arr) {
# 
#     int n = arr.size();
# 
#     for (int i = 0; i < n; i++) {
# 
#         for (int j = 0; j < n - 1; j++) {
# 
#             if (arr[j] > arr[j + 1]) {
# 
#                 swap(arr[j], arr[j + 1]);
#             }
#         }
#     }
# }
# 
# void parallelBubble(vector<int>& arr) {
# 
#     int n = arr.size();
# 
#     for (int i = 0; i < n; i++) {
# 
#         int start;
# 
#         if (i % 2 == 0)
#             start = 0;
#         else
#             start = 1;
# 
#         #pragma omp parallel for
#         for (int j = start; j < n - 1; j += 2) {
# 
#             if (arr[j] > arr[j + 1]) {
# 
#                 swap(arr[j], arr[j + 1]);
#             }
#         }
#     }
# }
# 
# void merge(vector<int>& arr, int left, int mid, int right) {
# 
#     vector<int> temp;
# 
#     int i = left;
#     int j = mid + 1;
# 
#     while (i <= mid && j <= right) {
# 
#         if (arr[i] <= arr[j]) {
# 
#             temp.push_back(arr[i]);
#             i++;
#         }
#         else {
# 
#             temp.push_back(arr[j]);
#             j++;
#         }
#     }
# 
#     while (i <= mid) {
# 
#         temp.push_back(arr[i]);
#         i++;
#     }
# 
#     while (j <= right) {
# 
#         temp.push_back(arr[j]);
#         j++;
#     }
# 
# 
#     for (int k = 0; k < temp.size(); k++) {
# 
#         arr[left + k] = temp[k];
#     }
# }
# 
# void sequentialMerge(vector<int>& arr, int left, int right) {
# 
#     if (left >= right)
#         return;
# 
#     int mid = (left + right) / 2;
# 
#     sequentialMerge(arr, left, mid);
#     sequentialMerge(arr, mid + 1, right);
# 
#     merge(arr, left, mid, right);
# }
# 
# void parallelMerge(vector<int>& arr, int left, int right) {
# 
#     if (left >= right)
#         return;
# 
#     int mid = (left + right) / 2;
# 
#     #pragma omp parallel sections
#     {
#         #pragma omp section
#         {
#             parallelMerge(arr, left, mid);
#         }
# 
#         #pragma omp section
#         {
#             parallelMerge(arr, mid + 1, right);
#         }
#     }
# 
#     merge(arr, left, mid, right);
# }
# 
# 
# void display(vector<int>& arr, int limit = 20) {
# 
#     for (int i = 0; i < limit; i++) {
# 
#         cout << arr[i] << " ";
#     }
# 
#     cout << "\n";
# }
# 
# 
# int main() {
# 
#     omp_set_num_threads(4);
# 
#     int n = 5000;
# 
#     vector<int> original(n);
# 
#     for (int i = 0; i < n; i++) {
# 
#         original[i] = rand() % 10000;
#     }
# 
#     vector<int> arr;
# 
# 
#     arr = original;
# 
#     auto start = high_resolution_clock::now();
# 
#     sequentialBubble(arr);
# 
#     auto end = high_resolution_clock::now();
# 
#     auto seqBubbleTime =
#         duration_cast<milliseconds>(end - start);
# 
# 
#     arr = original;
# 
#     start = high_resolution_clock::now();
# 
#     parallelBubble(arr);
# 
#     end = high_resolution_clock::now();
# 
#     auto parBubbleTime =
#         duration_cast<milliseconds>(end - start);
# 
# 
#     arr = original;
# 
#     start = high_resolution_clock::now();
# 
#     sequentialMerge(arr, 0, n - 1);
# 
#     end = high_resolution_clock::now();
# 
#     auto seqMergeTime =
#         duration_cast<milliseconds>(end - start);
# 
# 
#     arr = original;
# 
#     start = high_resolution_clock::now();
# 
#     parallelMerge(arr, 0, n - 1);
# 
#     end = high_resolution_clock::now();
# 
#     auto parMergeTime =
#         duration_cast<milliseconds>(end - start);
# 
# 
#     cout << "\n========== SORTING PERFORMANCE ==========\n";
# 
#     cout << "\nSequential Bubble Sort Time : "
#          << seqBubbleTime.count() << " ms";
# 
#     cout << "\nParallel Bubble Sort Time   : "
#          << parBubbleTime.count() << " ms";
# 
#     cout << "\nSequential Merge Sort Time  : "
#          << seqMergeTime.count() << " ms";
# 
#     cout << "\nParallel Merge Sort Time    : "
#          << parMergeTime.count() << " ms";
# 
#     cout << "\n\n========== COMPLETED ==========\n";
# 
#     return 0;
# }

!g++ sort.cpp -o sort -fopenmp

!./sort
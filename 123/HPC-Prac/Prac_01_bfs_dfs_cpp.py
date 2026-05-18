# -*- coding: utf-8 -*-
"""BFS_dfs.cpp

Practical: Parallel Breadth First Search and Depth First Search based on existing algorithms using
OpenMP
"""

# Commented out IPython magic to ensure Python compatibility.
# %%writefile sort.cpp
# #include <iostream>
# #include <vector>
# #include <queue>
# #include <stack>
# #include <omp.h>
# #include <list> // For thread-safe collection of results
# 
# using namespace std;
# 
# class Graph {
# 
#     int vertices;
#     vector<vector<int>> adj;
#     list<int> dfs_result_nodes; // To collect DFS results
#     omp_lock_t dfs_result_lock; // Lock for dfs_result_nodes and visited array
# 
# public:
# 
#     Graph(int v) {
#         vertices = v;
#         adj.resize(v);
#         omp_init_lock(&dfs_result_lock); // Initialize the lock
#     }
# 
#     ~Graph() {
#         omp_destroy_lock(&dfs_result_lock); // Destroy the lock
#     }
# 
#     // Add Edge
#     void addEdge(int u, int v) {
#         adj[u].push_back(v);
#         adj[v].push_back(u);
#     }
# 
#     // ---------------- PARALLEL BFS ----------------
#     void parallelBFS(int start) {
#         vector<bool> visited(vertices, false);
#         queue<int> q;
# 
#         visited[start] = true;
#         q.push(start);
# 
#         cout << "\nParallel BFS Traversal:\n";
# 
#         while (!q.empty()) {
#             int current;
#             #pragma omp critical
#             {
#                 current = q.front();
#                 q.pop();
#             }
#             cout << current << " ";
# 
#             #pragma omp parallel for
#             for (int i = 0; i < adj[current].size(); i++) {
#                 int neighbor = adj[current][i];
#                 if (!visited[neighbor]) {
#                     #pragma omp critical
#                     {
#                         if (!visited[neighbor]) {
#                             visited[neighbor] = true;
#                             q.push(neighbor);
#                         }
#                     }
#                 }
#             }
#         }
#         cout << "\n";
#     }
# 
#     // ---------------- PARALLEL DFS (Fixed with Tasks - Attempt 3) ----------------
#     void parallelDFSUtil(int node, vector<char>& visited) {
#         bool just_visited = false;
# 
#         // Use OpenMP lock for both visited array access and dfs_result_nodes access
#         omp_set_lock(&dfs_result_lock);
#         if (visited[node] == 0) { // 0 for unvisited, 1 for visited
#             visited[node] = 1;
#             just_visited = true;
#         }
#         omp_unset_lock(&dfs_result_lock);
# 
#         if (!just_visited) {
#             return; // Node was already visited by another task, so this task can exit
#         }
# 
#         // Add to results list (protected by the same lock)
#         omp_set_lock(&dfs_result_lock);
#         dfs_result_nodes.push_back(node);
#         omp_unset_lock(&dfs_result_lock);
# 
#         // Explore neighbors, spawning new tasks
#         #pragma omp taskgroup // Ensures all child tasks complete before this taskgroup exits
#         {
#             for (int neighbor : adj[node]) {
#                 #pragma omp task shared(visited, dfs_result_nodes, dfs_result_lock)
#                 {
#                     parallelDFSUtil(neighbor, visited);
#                 }
#             }
#         }
#     }
# 
#     void parallelDFS(int start) {
#         // Change visited from vector<bool> to vector<char> for better thread safety
#         vector<char> visited(vertices, 0); // Initialize all to 0 (unvisited)
#         dfs_result_nodes.clear(); // Clear previous results before new DFS traversal
# 
#         #pragma omp parallel shared(visited, dfs_result_nodes, dfs_result_lock)
#         {
#             #pragma omp single nowait
#             {
#                 #pragma omp task shared(visited, dfs_result_nodes, dfs_result_lock)
#                 {
#                     parallelDFSUtil(start, visited);
#                 }
#             }
#         } // Implicit barrier ensures all tasks complete here
# 
#         // Print results after all tasks are done
#         cout << "\nParallel DFS Traversal:\n";
#         for (int node : dfs_result_nodes) {
#             cout << node << " ";
#         }
#         cout << "\n";
#     }
# };
# 
# // ---------------- MAIN ----------------
# 
# int main() {
# 
#     omp_set_num_threads(4); // Use 4 threads
# 
#     int v = 6;
# 
#     Graph g(v);
# 
#     // Create Undirected Graph
# 
#     g.addEdge(0, 1);
#     g.addEdge(0, 2);
#     g.addEdge(1, 3);
#     g.addEdge(1, 4);
#     g.addEdge(2, 5);
# 
#     // BFS
#     g.parallelBFS(0);
# 
#     // DFS
#     g.parallelDFS(0);
# 
#     return 0;
# }
#

!g++ sort.cpp -o sort -fopenmp

!./sort
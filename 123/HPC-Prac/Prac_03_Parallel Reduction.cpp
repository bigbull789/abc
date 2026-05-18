//Parallel Reduction
//Practical: Implement Min, Max, Sum and Average operations using Parallel Reduction.
//%%writefile parallel_reduction.cpp
#include <iostream>
#include <vector>
#include <stdlib.h>
#include <limits.h>
#include <omp.h>

using namespace std;

int main() {

    vector<int> a(500);

    // Generate random numbers
    for(int i = 0; i < 500; i++)
        a[i] = rand() % 100;

    // Sequential variables
    int seqSum = 0, seqMin = INT_MAX, seqMax = INT_MIN;

    // Sequential Start Time
    double start1 = omp_get_wtime();

    for(int i = 0; i < a.size(); i++) {

        seqSum += a[i];

        if(a[i] < seqMin)
            seqMin = a[i];

        if(a[i] > seqMax)
            seqMax = a[i];
    }

    double end1 = omp_get_wtime();

    // Parallel variables
    int parSum = 0, parMin = INT_MAX, parMax = INT_MIN;

    // Parallel Start Time
    double start2 = omp_get_wtime();

    #pragma omp parallel for reduction(+:parSum) reduction(min:parMin) reduction(max:parMax)
    for(int i = 0; i < a.size(); i++) {

        parSum += a[i];

        if(a[i] < parMin)
            parMin = a[i];

        if(a[i] > parMax)
            parMax = a[i];
    }

    double end2 = omp_get_wtime();

    float avg = (float)parSum / a.size();

    // Display Array
    cout << "Array Elements : ";

    for(int i = 0; i < a.size(); i++)
        cout << a[i] << " ";

    // Sequential Output
    cout << "\n\nSequential Results";
    cout << "\nMinimum : " << seqMin;
    cout << "\nMaximum : " << seqMax;
    cout << "\nSum : " << seqSum;

    // Parallel Output
    cout << "\n\nParallel Results";
    cout << "\nMinimum : " << parMin;
    cout << "\nMaximum : " << parMax;
    cout << "\nSum : " << parSum;
    cout << "\nAverage : " << avg;

    // Time Comparison
    cout << "\n\nSequential Time : " << end1 - start1;
    cout << "\nParallel Time : " << end2 - start2;

    return 0;
}


//!g++ parallel_reduction -fopenmp -o par_reduction
//!./par_reduction

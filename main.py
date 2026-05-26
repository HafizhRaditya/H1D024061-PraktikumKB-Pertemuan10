import random
import matplotlib.pyplot as plt

# Mengimpor fungsi-fungsi dari file lain
from inisiasipopulasi import inisialisasi_populasi
from EvaluasiFitness import hitung_fitness
from selection import roulette_wheel_selection
from crossover import two_point_crossover
from mutation import inversion_mutation

# Data barang sesuai soal Pertemuan 10: (Nama, Keuntungan, Ukuran)
barang = [
    ("Barang1", 10, 5),
    ("Barang2", 40, 4),
    ("Barang3", 30, 6),
    ("Barang4", 50, 3),
    ("Barang5", 35, 7)
]

def run_ga(jumlah_generasi, jumlah_populasi, prob_crossover, prob_mutasi, kapasitas_tas):
    jumlah_gen = len(barang)
    populasi = inisialisasi_populasi(jumlah_populasi, jumlah_gen)
    
    best_fitness_list = []
    worst_fitness_list = []
    avg_fitness_list = []
    all_fitness = []
    
    best_individu = None
    best_fitness_overall = 0
    
    for generasi in range(jumlah_generasi):
        # 1. Evaluasi Fitness
        fitness_populasi = [hitung_fitness(individu, barang, kapasitas_tas) for individu in populasi]
        
        best_fitness = max(fitness_populasi)
        worst_fitness = min(fitness_populasi)
        avg_fitness = sum(fitness_populasi) / len(fitness_populasi)
        
        best_fitness_list.append(best_fitness)
        worst_fitness_list.append(worst_fitness)
        avg_fitness_list.append(avg_fitness)
        all_fitness.append(fitness_populasi.copy())
        
        if best_fitness > best_fitness_overall:
            best_fitness_overall = best_fitness
            index_best = fitness_populasi.index(best_fitness)
            best_individu = populasi[index_best]
            
        new_populasi = []
        
        # Looping untuk membuat generasi baru
        while len(new_populasi) < jumlah_populasi:
            # 2. Seleksi (menggunakan RWS sesuai NIM 6)
            parent1, idx1 = roulette_wheel_selection(populasi, fitness_populasi)
            
            available_indices = [i for i in range(len(populasi)) if i != idx1]
            if not available_indices:
                available_indices = [idx1]
                
            parent2, _ = roulette_wheel_selection(
                [populasi[i] for i in available_indices], 
                [fitness_populasi[i] for i in available_indices]
            )
            
            # 3. Crossover (menggunakan Two Point sesuai NIM 1)
            if random.random() < prob_crossover:
                anak1, anak2 = two_point_crossover(parent1, parent2)
            else:
                anak1, anak2 = parent1[:], parent2[:]
                
            # 4. Mutasi (menggunakan Inversion sesuai penjumlahan NIM 7)
            if random.random() < prob_mutasi:
                anak1 = inversion_mutation(anak1)
            if random.random() < prob_mutasi:
                anak2 = inversion_mutation(anak2)
                
            new_populasi.extend([anak1, anak2])
            
        populasi = new_populasi[:jumlah_populasi]

    # Menampilkan grafik perkembangan fitness
    plt.figure(figsize=(10, 6))
    for i in range(jumlah_generasi):
        x = [i+1]*len(all_fitness[i])
        y = all_fitness[i]
        plt.scatter(x, y, color='gray', alpha=0.1)
        
    plt.plot(range(1, jumlah_generasi+1), best_fitness_list, color='blue', label='Fitness Tertinggi')
    plt.plot(range(1, jumlah_generasi+1), worst_fitness_list, color='yellow', label='Fitness Terendah')
    plt.plot(range(1, jumlah_generasi+1), avg_fitness_list, color='red', label='Fitness Rata-rata')
    
    plt.title('Perkembangan Nilai Fitness - Pertemuan 10 (Knapsack)')
    plt.xlabel('Generasi')
    plt.ylabel('Nilai Keuntungan (Fitness)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Menampilkan barang yang terpilih
    selected_items = [barang[i][0] for i in range(len(best_individu)) if best_individu[i] == 1]
    selected_value = hitung_fitness(best_individu, barang, kapasitas_tas)
    selected_weight = sum([barang[i][2] for i in range(len(best_individu)) if best_individu[i] == 1])
    
    print("\n=========================================")
    print("HASIL OPTIMASI ALGORITMA GENETIKA")
    print("=========================================")
    print(f"Total Keuntungan Maksimal : {selected_value}")
    print(f"Kapasitas Gudang Terpakai : {selected_weight} dari {kapasitas_tas}")
    print("Kombinasi Barang Terpilih :")
    for item in selected_items:
        print(f" - {item}")
    print("=========================================\n")

# Eksekusi fungsi dengan batas ukuran gudang = 15
run_ga(
    jumlah_generasi=50,
    jumlah_populasi=20,
    prob_crossover=0.7,
    prob_mutasi=0.1,
    kapasitas_tas=15
)
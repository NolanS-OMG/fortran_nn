import numpy as np
import matplotlib.pyplot as plt
import h5py

FILE_PATH = '../data/spiral_data'

# 1. Definir la función proporcionada
def create_data(samples, classes):
    X = np.zeros((samples*classes, 2))
    y = np.zeros(samples*classes, dtype='uint8')
    for class_number in range(classes):
        ix = range(samples*class_number, samples*(class_number+1))
        # Radio
        r = np.linspace(0.0, 1, samples)
        # Ángulo (con ruido)
        t = np.linspace(class_number*4, (class_number+1)*4, samples) + np.random.randn(samples)*0.2
        # Coordenadas polares a cartesianas: r*sin(t), r*cos(t)
        X[ix] = np.c_[r*np.sin(t*2.5), r*np.cos(t*2.5)]
        # Asignar la etiqueta de clase
        y[ix] = class_number
    return X, y

def plot_spiral_data(file_path):
    """
    Lee datos de un archivo CSV y grafica las dos primeras columnas (características)
    separadas por colores según la tercera columna (etiqueta de clase).

    Parámetros:
    file_path (str): La ruta al archivo CSV.
    """
    try:
        # 1. Cargar los datos desde el archivo CSV
        # skiprows=1 omite la línea del encabezado
        # delimiter=',' especifica el separador
        data = np.loadtxt(file_path, delimiter=',', skiprows=1)

        # 2. Separar las características (X) y las etiquetas (y)
        # Las dos primeras columnas son las características (Feature_1, Feature_2)
        X = data[:, :2]
        # La última columna es la etiqueta de clase (Class_Label)
        y = data[:, 2].astype(int)

        # 3. Identificar el número de clases
        unique_classes = np.unique(y)
        num_classes = len(unique_classes)

        # 4. Configurar la gráfica
        plt.figure(figsize=(8, 6))

        # 5. Iterar sobre cada clase y graficar los puntos
        # Esto permite usar diferentes colores y leyendas para cada espiral
        for class_id in unique_classes:
            # Seleccionar solo los puntos que pertenecen a la clase actual
            mask = y == class_id
            plt.scatter(
                X[mask, 0],   # Característica 1 (eje X)
                X[mask, 1],   # Característica 2 (eje Y)
                label=f'Espiral {class_id}',
                s=20          # Tamaño de los puntos
            )

        # 6. Añadir títulos y etiquetas
        plt.title(f'Visualización del Conjunto de Datos de Espirales ({num_classes} Clases)')
        plt.xlabel('Feature 1 (X)')
        plt.ylabel('Feature 2 (Y)')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.axis('equal') # Para asegurar que las espirales no se distorsionen
        plt.show()

    except FileNotFoundError:
        print(f"❌ Error: El archivo '{file_path}' no se encontró.")
    except Exception as e:
        print(f"❌ Ocurrió un error al procesar el archivo: {e}")

def generate_csv_data(file_path):
    # 2. Generar los datos
    SAMPLES = 100
    CLASSES = 3
    X, y = create_data(SAMPLES, CLASSES)

    # 3. Combinar las características (X) y las etiquetas (y)
    # X tiene 2 columnas (características), y tiene 1 columna (etiqueta)
    # np.c_ une las matrices horizontalmente.
    data = np.c_[X, y]

    # 4. Guardar en un archivo CSV
    # Especificamos los encabezados para mayor claridad.
    # fmt='%.4f' formatea las características como números flotantes con 4 decimales.
    # fmt='%d' formatea la etiqueta como un entero.
    np.savetxt(
        file_path,
        data,
        delimiter=',',
        header='Feature_1,Feature_2,Class_Label',
        comments='',  # Evita que NumPy añada '#' a la línea de encabezado
        fmt=['%.4f', '%.4f', '%d']
    )

    print(f"✅ Archivo 'spiral_data.csv' creado exitosamente con {SAMPLES * CLASSES} filas.")
    print("Las columnas son: Feature_1, Feature_2, Class_Label.")

def generate_hdf5_data(file_path):
    """Genera los datos de espiral y los guarda en un archivo HDF5."""
    SAMPLES = 100
    CLASSES = 3
    X, y = create_data(SAMPLES, CLASSES)

    # Crear y abrir el archivo HDF5
    try:
        with h5py.File(file_path, 'w') as f:
            # Crear datasets para las características (X) y las etiquetas (y)
            # Esto es equivalente a guardar dos matrices en el mismo archivo.
            f.create_dataset('X_features', data=X, compression="gzip")
            f.create_dataset('Y_labels', data=y, compression="gzip")
        
        print(f"✅ Archivo '{file_path}' creado exitosamente con {SAMPLES * CLASSES} muestras.")
        print("Contiene los datasets: 'X_features' (2D) y 'Y_labels' (1D).")
    except Exception as e:
        print(f"❌ Error al crear el archivo HDF5. Asegúrese de tener 'h5py' instalado.")
        print(f"Error: {e}")

if __name__ == "__main__":
    # generate_csv_data("{}.csv".format(FILE_PATH))
    # plot_spiral_data(FILE_PATH)
    generate_hdf5_data("{}.h5".format(FILE_PATH))
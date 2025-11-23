PROGRAM nn
  USE layer_module
  IMPLICIT NONE
  
  ! El módulo HDF5 es necesario para leer archivos HDF5.
  ! Si no tiene HDF5, la carga está simulada en la subrutina.
  ! USE HDF5_MODULE_NAME 
  
  ! ==========================================================
  ! Comandos para compilar y ejecutar (¡Incluya ambos archivos!)
  ! gfortran -ffree-form layer_dense.f90 nn.f90 -o nn <opciones-de-enlace-HDF5>
  ! ./nn
  ! ==========================================================
  
  ! 1. Declaración de la "instancia" de la clase
  TYPE(layer_dense_type) :: layer1
  
  ! Datos de entrada (X, y) ahora son ALLOCATABLE para adaptarse al tamaño del HDF5
  REAL, DIMENSION(:, :), ALLOCATABLE :: batch_inputs ! X (Features)
  REAL, DIMENSION(:), ALLOCATABLE :: class_labels    ! y (Labels)
  REAL, DIMENSION(:, :), ALLOCATABLE :: layer1_output
  
  ! -----------------------------------------------------------------
  ! PASO CRÍTICO: Cargar los datos desde el archivo HDF5 (Simulado)
  ! -----------------------------------------------------------------
  print *, "--- Cargando datos desde spiral_data.h5 (Simulado) ---"
  CALL read_hdf5_data(batch_inputs, class_labels)
  
  ! Verificar que los datos se hayan cargado
  IF (.NOT. ALLOCATED(batch_inputs)) THEN
    print *, "ERROR: No se pudo cargar el dataset HDF5."
    STOP
  END IF
  
  ! Obtener dimensiones del dataset cargado
  INTEGER :: batch_size, n_features
  batch_size = SIZE(batch_inputs, dim=1)
  n_features = SIZE(batch_inputs, dim=2) ! Debería ser 2
  
  print *, "--- Simulando: dense1 = Layer_Dense(2, 3) ---"
  
  ! 2. Inicializar la capa (n_inputs = n_features, n_neurons = 3)
  CALL initialize_layer(layer1, n_features, 3)
  
  ! 3. Ejecutar el forward pass (dense1.forward(X))
  print *, "--- Ejecutando forward pass con ", batch_size, " muestras ---"
  CALL forward_pass(layer1, batch_inputs, layer1_output)
  
  ! Mostrar el resultado
  print *, "--- Output (Forward Pass) ---"
  print *, "Muestras procesadas: ", SIZE(layer1_output, dim=1)
  print *, "Primeras 5 salidas:"
  CALL print_matrix(layer1_output(1:MIN(5, SIZE(layer1_output, dim=1)), :))
  
  ! Limpieza
  IF (ALLOCATED(layer1_output)) DEALLOCATE(layer1_output)
  IF (ALLOCATED(batch_inputs)) DEALLOCATE(batch_inputs)
  IF (ALLOCATED(class_labels)) DEALLOCATE(class_labels)
  IF (ALLOCATED(layer1%weights)) DEALLOCATE(layer1%weights)
  IF (ALLOCATED(layer1%biases)) DEALLOCATE(layer1%biases)

  print *, "Presione ENTER para salir..."
  CALL wait_for_enter()
  
CONTAINS
  ! -----------------------------------------------------------------
  ! SUBRUTINA: Simulación de la lectura de datos HDF5
  ! -----------------------------------------------------------------
  SUBROUTINE read_hdf5_data(X, y)
    REAL, DIMENSION(:, :), ALLOCATABLE, INTENT(OUT) :: X
    REAL, DIMENSION(:), ALLOCATABLE, INTENT(OUT) :: y
    
    ! --- SIMULACIÓN DE DATOS (REEMPLAZAR POR LLAMADAS HDF5 REALES) ---
    INTEGER, PARAMETER :: SAMPLES_PER_CLASS = 100
    INTEGER, PARAMETER :: N_CLASSES = 3
    INTEGER, PARAMETER :: TOTAL_SAMPLES = SAMPLES_PER_CLASS * N_CLASSES
    
    ! 1. Asignar memoria para 300 muestras x 2 features
    ALLOCATE(X(TOTAL_SAMPLES, 2))
    ALLOCATE(y(TOTAL_SAMPLES))
    
    ! 2. Llenar con números aleatorios para simular los datos cargados
    CALL RANDOM_NUMBER(X)
    X = 0.1 * X
    
    y = 0.0 ! Etiquetas no necesarias para el forward pass
    
    print *, "Dataset simulado cargado: (", SIZE(X, dim=1), " muestras,", SIZE(X, dim=2), " features)"
    ! -------------------------------------------------------------
    
  END SUBROUTINE read_hdf5_data

  ! Subrutina auxiliar para imprimir matrices
  SUBROUTINE print_matrix(M)
    REAL, DIMENSION(:, :), intent(in) :: M
    INTEGER :: i, n_cols
    
    n_cols = SIZE(M, dim=2)
    
    do i = 1, SIZE(M, dim=1)
      ! Formato dinámico, usando la notación de repetición de Fortran
      WRITE(*, '(' // TRIM(ADJUSTL(CHAR(ICHAR('0') + n_cols))) // 'F12.6)') M(i, 1:n_cols) 
    end do
  END SUBROUTINE print_matrix

  SUBROUTINE wait_for_enter()
    character :: pausa_key
    
    ! Leer un carácter para pausar la ejecución
    read(*, '(A1)') pausa_key
  END SUBROUTINE wait_for_enter
  
END PROGRAM nn
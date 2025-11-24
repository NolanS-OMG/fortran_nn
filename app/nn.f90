PROGRAM nn
  USE layer_module
  IMPLICIT NONE
  
  ! ==========================================================
  !           BLOQUE DE DECLARACIONES
  ! ==========================================================
  
  ! 1. Declaración de la "instancia" de la clase
  TYPE(layer_dense_type) :: layer1
  
  ! Variables ALLOCATABLE para los datos
  REAL, DIMENSION(:, :), ALLOCATABLE :: batch_inputs ! X (Features)
  INTEGER, DIMENSION(:), ALLOCATABLE :: class_labels ! y (Labels)
  REAL, DIMENSION(:, :), ALLOCATABLE :: layer1_output
  
  ! Variables para almacenar dimensiones (MOVIDAS AQUÍ)
  INTEGER :: batch_size, n_features
  
  ! ==========================================================
  !           INSTRUCCIONES EJECUTABLES
  ! ==========================================================
  
  print *, "--- Usando datos de prueba (Hardcoded Data) ---"
  
  ! Definición de un pequeño conjunto de datos (4 muestras, 2 características)
  ALLOCATE(batch_inputs(4, 2))
  batch_inputs(1, :) = [1.0, 2.0]
  batch_inputs(2, :) = [2.0, 3.0]
  batch_inputs(3, :) = [3.0, 4.0]
  batch_inputs(4, :) = [4.0, 5.0]

  ! Etiquetas de clase
  ALLOCATE(class_labels(4))
  class_labels = [0, 1, 0, 1] 
  
  ! Verificar que los datos se hayan asignado
  IF (.NOT. ALLOCATED(batch_inputs)) THEN
    print *, "ERROR: No se pudo asignar el dataset de prueba."
    STOP
  END IF
  
  ! Asignar dimensiones (ESTO ES UNA ASIGNACIÓN, NO DECLARACIÓN)
  batch_size = SIZE(batch_inputs, dim=1)
  n_features = SIZE(batch_inputs, dim=2)
  
  print *, "--- Inicializando: dense1 = Layer_Dense(2, 3) ---"
  
  ! 2. Inicializar la capa (n_inputs = n_features, n_neurons = 3)
  CALL initialize_layer(layer1, n_features, 3)
  
  ! 3. Ejecutar el forward pass (dense1.forward(X))
  print *, "--- Ejecutando forward pass con ", batch_size, " muestras ---"
  CALL forward_pass(layer1, batch_inputs, layer1_output)
  
  ! Mostrar el resultado
  print *, "--- Output (Forward Pass) ---"
  print *, "Muestras procesadas: ", SIZE(layer1_output, dim=1)
  print *, "Primeras 4 salidas:"
  CALL print_matrix(layer1_output(1:MIN(4, SIZE(layer1_output, dim=1)), :))
  
  ! Limpieza
  IF (ALLOCATED(layer1_output)) DEALLOCATE(layer1_output)
  IF (ALLOCATED(batch_inputs)) DEALLOCATE(batch_inputs)
  IF (ALLOCATED(class_labels)) DEALLOCATE(class_labels)
  IF (ALLOCATED(layer1%weights)) DEALLOCATE(layer1%weights)
  IF (ALLOCATED(layer1%biases)) DEALLOCATE(layer1%biases)

  print *, "Presione ENTER para salir..."
  CALL wait_for_enter()
  
CONTAINS
  
  ! Subrutina auxiliar para imprimir matrices
  SUBROUTINE print_matrix(M)
    REAL, DIMENSION(:, :), intent(in) :: M
    INTEGER :: i, n_cols
    
    n_cols = SIZE(M, dim=2)
    
    do i = 1, SIZE(M, dim=1)
      ! Formato dinámico
      WRITE(*, '(' // TRIM(ADJUSTL(CHAR(ICHAR('0') + n_cols))) // 'F12.6)') M(i, 1:n_cols) 
    end do
  END SUBROUTINE print_matrix

  SUBROUTINE wait_for_enter()
    character :: pausa_key
    read(*, '(A1)') pausa_key
  END SUBROUTINE wait_for_enter
  
END PROGRAM nn
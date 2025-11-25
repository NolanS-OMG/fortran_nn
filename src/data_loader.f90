MODULE data_loader_module
    
    ! =========================================================
    ! Dependencia de h5fortran
    ! =========================================================
    ! Usamos los módulos específicos para lectura de reales e enteros.
    USE h5fortran_real, ONLY: h5read_real
    USE h5fortran_int,  ONLY: h5read_int
    
    IMPLICIT NONE
    PUBLIC :: load_spiral_data

CONTAINS
    
    SUBROUTINE load_spiral_data(filepath, batch_inputs, class_labels)
        ! Carga los datos de espirales (Features y Labels) usando h5read.
        
        ! Argumentos
        CHARACTER(LEN=*), INTENT(IN) :: filepath
        REAL, DIMENSION(:, :), ALLOCATABLE, INTENT(OUT) :: batch_inputs ! X (Features)
        INTEGER, DIMENSION(:), ALLOCATABLE, INTENT(OUT) :: class_labels ! y (Labels)

        ! Variables internas
        INTEGER :: ierr ! Código de error
        
        print *, "Intentando cargar datos desde: ", TRIM(filepath)

        ! 1. Leer el dataset 'features' (X)
        ! h5read_real abre, lee y asigna automáticamente batch_inputs (matriz de REAL).
        CALL h5read_real(filepath, "features", batch_inputs, ierr=ierr)
        
        IF (ierr /= 0) THEN
            WRITE(*, *) "ERROR: Falló al leer el dataset 'features' (ierr: ", ierr, ")."
            STOP
        END IF

        ! 2. Leer el dataset 'labels' (y)
        ! h5read_int abre, lee y asigna automáticamente class_labels (vector de INTEGER).
        CALL h5read_int(filepath, "labels", class_labels, ierr=ierr)
        
        IF (ierr /= 0) THEN
            WRITE(*, *) "ERROR: Falló al leer el dataset 'labels' (ierr: ", ierr, ")."
            STOP
        END IF
        
        ! Verificación
        print *, "Datos cargados exitosamente."
        print *, "  Muestras (batch_size): ", SIZE(batch_inputs, dim=1)
        print *, "  Características (n_features): ", SIZE(batch_inputs, dim=2)

    END SUBROUTINE load_spiral_data

END MODULE data_loader_module
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors

directory = '/media/kunj/One Touch/ymap/tile_y_map/'

N = 1
PIX_X = 2000
PIX_Y = 2000
#AVG = 5
#cy = np.zeros([8000, 8000])
cy = np.zeros([2000, 2000])
for i in range(N):
    number = i
    name = 'tile' + str(number) + '.npz'
    dname = directory + name
    f = np.load(dname)
    idx = i//20
    idy = i%20
    print(idx, idy)
    x1 = idx*2000
    x2 = (idx+1)*2000
    y1 = idy*2000
    y2 = (idy + 1)*2000
    data = f['arr_0']
    #new_shape = (400, 5, 400, 5)
    #data_avg = np.reshape(data, new_shape).mean(axis = (1,3))
    cy[x1:x2, y1:y2] = data

#average_factor = 5
#new_shape = (800, 5, 800, 5)
#cy_averaged = cy.reshape(new_shape).mean(axis = (1,3))

xmin = 0
xmax = 20
ymin = 0
ymax = 20
norm = matplotlib.colors.SymLogNorm(linthresh = 1e-6, vmin = 0, vmax = cy.max())

plt.imshow(cy.T, origin = 'lower', extent = [xmin, xmax, ymin, ymax], norm = norm)
plt.colorbar()
plt.xlabel('x [cMpc/h]')
plt.ylabel('y [cMpc/h]')
plt.title('Tile 0')
plt.savefig('Tile0.png')
plt.show()

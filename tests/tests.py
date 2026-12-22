from argovisHelpers import helpers
from argovisHelpers import analysis
import datetime, pytest, numpy, scipy, xarray, gsw, warnings, pandas

@pytest.fixture
def apiroot():
    return 'http://api:8080'

@pytest.fixture
def apikey():
    return 'developer'

def test_argofetch(apiroot, apikey):
    '''
    check basic behavior of argofetch
    '''

    profile = helpers.argofetch('/argo', options={'id': '13857_068'}, apikey=apikey, apiroot=apiroot)[0]
    assert len(profile) == 1, 'should have returned exactly one profile'
    assert profile[0]['geolocation'] == { "type" : "Point", "coordinates" : [ -26.257, 3.427 ] }, 'fetched wrong profile'

    profile = helpers.argofetch('argo', options={'id': '13857_068'}, apikey=apikey, apiroot=apiroot)[0]
    assert len(profile) == 1, 'leading / on route shouldnt affect results'
    profile = helpers.argofetch('/argo', options={'id': '13857_068'}, apikey=apikey, apiroot=apiroot+'/')[0]
    assert len(profile) == 1, 'extra slashes betwen apiroot and route shouldnt matter'

def test_argofetch_numpy(apiroot, apikey):
    '''
    make sure argofetch doesnt freak out when regions are defined with numpy types
    '''
    profile = helpers.argofetch('/argo', options={'box': [[numpy.float64(-27.0), numpy.float64(3.0)], [numpy.float64(-26.0), numpy.float64(4.0)]]}, apikey=apikey, apiroot=apiroot)[0]
    assert len(profile) == 1

def test_argofetch_404(apiroot, apikey):
    '''
    check various flavors of 404
    '''

    # typoed route should give an error
    profile = helpers.argofetch('/agro', options={'startDate':'2022-02-01T00:00:00Z', 'endDate':'2022-02-02T00:00:00Z'}, apikey=apikey, apiroot=apiroot)[0]
    assert profile['message'] == 'not found'

    # valid search with no results should give an empty list
    profile = helpers.argofetch('/argo', options={'startDate':'2072-02-01T00:00:00Z', 'endDate':'2072-02-02T00:00:00Z'}, apikey=apikey, apiroot=apiroot)[0]
    assert profile == []

def test_bulky_fetch(apiroot, apikey):
    '''
    make sure argofetch handles rapid requests for the whole globe reasonably
    '''

    result = []
    delay = 0
    for i in range(3):
        request = helpers.argofetch('/grids/rg09', options={'startDate': '2004-01-01T00:00:00Z', 'endDate': '2004-02-01T00:00:00Z', 'data':'rg09_temperature'}, apikey='regular', apiroot=apiroot)
        result += request[0]
        delay += request[1]
    assert len(result) == 60, 'should have found 20x3 grid docs'
    assert delay > 0, 'should have experienced at least some rate limiter delay'

def test_polygon(apiroot, apikey):
    '''
    make sure polygons are getting handled properly
    '''

    profile = helpers.argofetch('/argo', options={'polygon': [[-26,3],[-27,3],[-27,4],[-26,4],[-26,3]]}, apikey=apikey, apiroot=apiroot)[0]
    assert len(profile) == 1, 'polygon encompases exactly one profile'

def test_data_inflate(apiroot, apikey):
    '''
    check basic behavior of data_inflate
    '''

    data_doc = {
        'data': [[1,2,3],[4,5,6]],
        'data_info': [['a','b'],[],[]]
    }
    inflate = helpers.data_inflate(data_doc)
    print(inflate)
    assert inflate == [{'a':1, 'b':4}, {'a':2, 'b':5}, {'a':3, 'b':6}], f'simple array didnt inflate correctly, got {inflate}'

def test_find_key(apiroot, apikey):
    '''
    check basic behavior of find_key
    '''

    data = {'metadata': ['meta'], 'a': 1, 'b':2, 'c':3}
    meta = {'_id': 'meta', 'a': 4, 'd':5}

    assert helpers.find_key('a', data, meta) == 1, 'find_key should select the entry from data_doc if key appears in both data and metadata'
    assert helpers.find_key('d', data, meta) == 5, 'find_key should look in meta doc'


def test_parsetime(apiroot, apikey):
    '''
    check basic behavior of parsetime
    '''

    datestring = '1999-12-31T23:59:59.999999Z'
    dtime = datetime.datetime(1999, 12, 31, 23, 59, 59, 999999)

    assert helpers.parsetime(datestring) == dtime, 'date string should have been converted to datetime.datetime'
    assert helpers.parsetime(helpers.parsetime(datestring)) == datestring, 'parsetime should be its own inverse'

def test_parsetime(apiroot, apikey):
    '''
    check small-year behavior of parsetime
    '''

    datestring = '0001-12-31T23:59:59.999999Z'
    dtime = datetime.datetime(1, 12, 31, 23, 59, 59, 999999)

    assert helpers.parsetime(datestring) == dtime, 'date string should have been converted to datetime.datetime'
    assert helpers.parsetime(helpers.parsetime(datestring)) == datestring, 'parsetime should be its own inverse'

def test_query(apiroot, apikey):
    '''
    check basic behavior of query
    '''

    response = helpers.query('/tc', options={'startDate': '1851-05-26T00:00:00Z', 'endDate': '1852-01-01T00:00:00Z'}, apikey=apikey, apiroot=apiroot)
    assert len(response) == 9, f'should be able to query entire globe for 6 months, with time divisions landing exactly on one timestamp, and get back 9 tcs, instead got {response}'

def test_big_poly(apiroot, apikey):
    '''
    query with polygon big enough to trigger lune slices behind the scenes
    note  TC ID AL041851_18510816000000 is fudged to sit on longitude 45, right on a lune boundary
    '''

    response = helpers.query('/tc', options={'startDate': '1851-05-26T00:00:00Z', 'endDate': '1852-01-01T00:00:00Z', 'polygon': [[-40,60],[-100,60],[-100,-60],[-40,-60],[-40,60]]}, apikey=apikey, apiroot=apiroot)
    assert len(response) == 9, f'should be able to query entire globe for 6 months, with time divisions landing exactly on one timestamp, and get back 9 tcs, instead got {len(response)}'


def test_query_vocab(apiroot, apikey):
    '''
    check basic behavior of vocab query
    '''

    response = helpers.query('/cchdo/vocabulary', options={'parameter': 'woceline',}, apikey=apikey, apiroot=apiroot)
    assert response == ["A12", "AR08", "SR04"], f'should be able to query woceline vocab, instead got {response}'

def test_units_inflate(apiroot, apikey):
    '''
    check basic behavior of units_inflate
    '''

    data = {'metadata': ['meta'], 'data_info': [['a', 'b', 'c'],['x', 'units'],[[0, 'dbar'],[1, 'kelvin'],[2, 'psu']]]}
    units = helpers.units_inflate(data) 

    assert units == {'a': 'dbar', 'b': 'kelvin', 'c': 'psu'}, f'failed to reconstruct units dict, got {units}'

def test_combine_data_lists(apiroot, apikey):
    '''
    check basic behavior of combine_data_lists
    '''

    a = [[1,2],[3,4]]
    b = [[5,6],[7,8]]
    c = [[10,11],[12,13]]
    assert helpers.combine_data_lists([a]) == [[1,2],[3,4]], 'failed to combine a single data list'
    assert helpers.combine_data_lists([a,b]) == [[1,2,5,6],[3,4,7,8]], 'failed to combine two data lists'
    assert helpers.combine_data_lists([a,b,c]) == [[1,2,5,6,10,11],[3,4,7,8,12,13]], 'failed to combine three data lists'


def test_timeseries_recombo(apiroot, apikey):
    '''
    make sure a timeseries request that gets forcibly sliced is recombined correctly
    '''

    slice_response = helpers.query('/timeseries/ccmpwind', options={'startDate':'1995-01-01T00:00:00Z', 'endDate':'2019-01-01T00:00:00Z', 'polygon': [[-10,-10],[10,-10],[10,10],[-10,10],[-10,-10]], 'data':'all'}, apikey=apikey, apiroot=apiroot)
    noslice_response = helpers.query('/timeseries/ccmpwind', options={'startDate':'1995-01-01T00:00:00Z', 'endDate':'2019-01-01T00:00:00Z', 'id': '0.125_0.125', 'data':'all'}, apikey=apikey, apiroot=apiroot)

    assert slice_response[0]['data'] == noslice_response[0]['data'], 'mismatch on data recombination'
    assert slice_response[0]['timeseries'] == noslice_response[0]['timeseries'], 'mismatch on timestamp recombination'

def test_timeseries_recombo_edges(apiroot, apikey):
    '''
    check some edgecases of timeseries recombo
    '''

    response = helpers.query('/timeseries/ccmpwind', options={'startDate':'1995-01-01T00:00:00Z', 'endDate':'2019-01-01T00:00:00Z', 'polygon': [[-10,-10],[10,-10],[10,10],[-10,10],[-10,-10]]}, apikey=apikey, apiroot=apiroot)
    assert 'data' not in response[0], 'make sure timeseries recombination doesnt coerce a data key onto a document that shouldnt have one'
    response = helpers.query('/timeseries/ccmpwind', options={'polygon': [[-10,-10],[10,-10],[10,10],[-10,10],[-10,-10]]}, apikey=apikey, apiroot=apiroot)
    assert 'timeseries' not in response[0], 'make sure timeseries recombination doesnt coerce a timeseries key onto a document that shouldnt have one'

def test_generate_global_cells(apiroot, apikey):
    '''
    check basic behavor of generate_global_cells
    '''

    assert len(helpers.generate_global_cells()) == 2592, 'global 5x5 grid generated wrong number of cells'
    assert helpers.generate_global_cells()[0] == [[-180,-90],[-175,-90],[-175,-85],[-180,-85],[-180,-90]], 'first cell of globabl 5x5 grid generated incorrectly'

def test_polygon_area():
    '''
    the northern hemisphere, drawn as a box from the equator to the pole,
    should cover half the surface area of a sphere: 2 * pi * radius^2
    '''

    northern_hemisphere = [[-180,0],[180,0],[180,90],[-180,90],[-180,0]]
    earth_radius = 6378137 # meters
    half_a_sphere = 2 * numpy.pi * earth_radius**2

    assert numpy.isclose(helpers.polygon_area(northern_hemisphere), half_a_sphere), 'northern hemisphere should be half the area of the globe'

def test_slice_timesteps_box_matches_polygon():
    '''
    a box and the same region written out as a polygon cover the same area,
    so they should get sliced into the same time steps
    '''

    dates = {'startDate': '2000-01-01T00:00:00Z', 'endDate': '2020-01-01T00:00:00Z'}
    as_box = {'box': [[-60,10],[-20,50]]}
    as_polygon = {'polygon': [[-60,10],[-20,10],[-20,50],[-60,50],[-60,10]]}

    box_times = helpers.slice_timesteps({**dates, **as_box}, 'argo')
    polygon_times = helpers.slice_timesteps({**dates, **as_polygon}, 'argo')

    assert len(box_times) > 2, 'this region and time span should be big enough to need slicing'
    assert box_times == polygon_times, 'a box and the equivalent polygon should be sliced identically'

def test_slice_timesteps_dateline_box():
    '''
    a box that crosses the dateline can be written two ways:
    wrapped, with the eastern edge at -170, or unwrapped, with it at 190.
    these are the same 20 degree wide box, so they should get sliced into the same time steps
    '''

    dates = {'startDate': '2000-01-01T00:00:00Z', 'endDate': '2020-01-01T00:00:00Z'}
    wrapped = {'box': [[170,-10],[-170,10]]}
    unwrapped = {'box': [[170,-10],[190,10]]}

    wrapped_times = helpers.slice_timesteps({**dates, **wrapped}, 'argo')
    unwrapped_times = helpers.slice_timesteps({**dates, **unwrapped}, 'argo')

    assert wrapped_times == unwrapped_times, 'a box crossing the dateline should be sliced the same whether or not its longitudes wrap'

def test_slice_timesteps_dateline_polygon():
    '''
    same idea as the dateline box test, but for a polygon:
    the same 20 degree wide square, written with its eastern edge at -170 (wrapped) or 190 (unwrapped),
    should get sliced into the same time steps
    '''

    dates = {'startDate': '2000-01-01T00:00:00Z', 'endDate': '2020-01-01T00:00:00Z'}
    wrapped = {'polygon': [[170,-10],[-170,-10],[-170,10],[170,10],[170,-10]]}
    unwrapped = {'polygon': [[170,-10],[190,-10],[190,10],[170,10],[170,-10]]}

    wrapped_times = helpers.slice_timesteps({**dates, **wrapped}, 'argo')
    unwrapped_times = helpers.slice_timesteps({**dates, **unwrapped}, 'argo')

    assert wrapped_times == unwrapped_times, 'a polygon crossing the dateline should be sliced the same whether or not its longitudes wrap'

def test_split_polygon():
    '''
    a 10 degree x 10 degree square should split into four 5x5 squares
    '''

    square = [[0,0],[10,0],[10,10],[0,10],[0,0]]
    pieces = helpers.split_polygon(square)

    assert len(pieces) == 4, 'a 10x10 degree square should be split into four 5x5 pieces'
    for piece in pieces:
        assert len(piece) == 5, 'each piece should be a closed square: four corners, with the first repeated at the end'

def test_split_polygon_multipolygon():
    '''
    an upside-down U shape: two legs hanging down from a bar across the top.
    the bottom 5x5 box cuts through both legs but misses the bar,
    so that one box contains two separate pieces (a MultiPolygon).
    '''

    upside_down_u = [[0,0],[1,0],[1,6],[3,6],[3,0],[4,0],[4,8],[0,8],[0,0]]
    pieces = helpers.split_polygon(upside_down_u)

    assert len(pieces) == 3, 'expected the two leg bottoms plus the top of the U'
    assert [0.0, 0.0] in pieces[0], 'first piece should be the bottom of the left leg'
    assert [3.0, 0.0] in pieces[1], 'second piece should be the bottom of the right leg'
    assert [4.0, 8.0] in pieces[2], 'third piece should be the top of the U'

def test_dont_wrap_dateline(apiroot, apikey):
    '''
    check basic behavior of dont_wrap_dateline
    '''

    assert helpers.dont_wrap_dateline([[-175,0],[-175,10],[175,10],[175,0],[-175,0]]) == [[185,0],[185,10],[175,10],[175,0],[185,0]], 'basic dateline unwrap failed'
    assert helpers.dont_wrap_dateline([[-175,0],[175,0],[175,10],[-175,10],[-175,0]]) == [[185,0],[175,0],[175,10],[185,10],[185,0]], 'unwrap cw'
    assert helpers.dont_wrap_dateline([[5,0],[-5,0],[-5,5],[5,5],[5,0]]) == [[5,0],[-5,0],[-5,5],[5,5],[5,0]], 'unwrap shoudnt affect meridian crossing'

def test_big_time_slice(apiroot, apikey):
    '''
    check that slicing in a query with a long time range and polygon is working correctly
    '''

    natlantic = [[-52.91015625000001,57.57635026510582],[-47.4609375,58.59841337380398],[-41.13281250000001,58.96285043960036],[-36.12304687500001,58.73552560169896],[-28.828125000000004,58.781109991263875],[-24.433593750000004,58.91750479454867],[-17.929687500000004,58.82663462015099],[-12.216796875000002,58.50670551226914],[-12.392578125,41.263494202188674],[-20.126953125000004,41.06499545917395],[-28.388671875000004,41.592988409051024],[-37.44140625000001,40.865895731685946],[-45.87890625,41.78988186577712],[-52.11914062500001,41.724317678639935],[-52.91015625000001,57.57635026510582]]
    options = {
        'startDate': '2000-01-01T00:00:00Z',
        'endDate': '2021-01-01T00:00:00Z',
        'polygon': natlantic,
        'presRange': '0,100',
        'compression': 'minimal',
        'data': 'doxy,1'
    }
    response = helpers.query('/argo', options=options, apikey='regular', apiroot=apiroot)
    print(response)
    assert len(response) == 0, 'query should run to completion with no result'

def test_mask_far_interps():

    insitu_pres = numpy.array([0.,1.,2.,3.,4.,5.,6.,7.,8.,9.,15.])
    interp_pres = numpy.array([4.5, 25, 25.1]) # note its not this function's job to disqualify levels outside of the range of measurements, only interpolated levels that don't have a close neighbor.
    interp_vals = numpy.array([0.,1.,2.])

    assert numpy.allclose(analysis.mask_far_interps(insitu_pres, interp_pres, interp_vals), [0,1,numpy.nan],equal_nan=True), 'basic mask'

def test_mask_far_interps_exact_level():
    # a requested level that exactly matches a measured level needs no interpolation,
    # so it should never be masked for being far from its neighbors.

    # matched level is shallower than 50 dbar (radius 50), next measurement is 90 dbar deeper
    masked = analysis.mask_far_interps([0., 10., 100.], [10.], numpy.array([2.]))
    assert not numpy.ma.is_masked(masked), 'exact level match should not be masked, level < 50 dbar'

    # matched level is between 50 and 150 dbar (radius 150), next measurement is 200 dbar deeper
    masked = analysis.mask_far_interps([0., 100., 300.], [100.], numpy.array([2.]))
    assert not numpy.ma.is_masked(masked), 'exact level match should not be masked, level between 50 and 150 dbar'

    # matched level is deeper than 150 dbar (radius 500), next measurement is 600 dbar deeper
    masked = analysis.mask_far_interps([0., 200., 800.], [200.], numpy.array([2.]))
    assert not numpy.ma.is_masked(masked), 'exact level match should not be masked, level > 150 dbar'

    # matched level is the shallowest measurement
    masked = analysis.mask_far_interps([10., 100.], [10.], numpy.array([2.]))
    assert not numpy.ma.is_masked(masked), 'exact level match should not be masked, shallowest level'

    # same thing end to end: the measured value should come straight back
    interp, flag = analysis.interpolate_to_levels([0., 10., 100.], [1., 2., 3.], [10.])
    assert not numpy.ma.is_masked(interp), 'interpolating to a measured level should not be masked'
    assert numpy.isclose(interp[0], 2.), 'interpolating to a measured level should return the measured value'

    # a level that is not measured, and is too far from a neighbor, should still be masked
    masked = analysis.mask_far_interps([0., 10., 100.], [30.], numpy.array([2.]))
    assert numpy.ma.is_masked(masked), 'level inside a large gap should still be masked'

def test_interpolate_to_levels():

    profile_levels = [1,2,3,4,5]
    profile_temperature = [10,20,30,40,50]
    degen_levels = [1,1,3,4,5]

    assert numpy.allclose(analysis.interpolate_to_levels(profile_levels, profile_temperature, [1.5,2.5,3.5,4.5])[0], [15,25,35,45]), 'basic interp'
    assert numpy.allclose(analysis.interpolate_to_levels(profile_levels, profile_temperature, [1.5,2.5,3.5,4.5])[1], 0), 'basic interp flagging'
    assert numpy.allclose(analysis.interpolate_to_levels(profile_levels, profile_temperature, [2,4,6])[0], [20,40, numpy.nan], equal_nan=True), 'dont run off end of insitu data'
    assert numpy.allclose(analysis.interpolate_to_levels(profile_levels, profile_temperature, [0.9999,2,4])[0], [numpy.nan,20,40], equal_nan=True), 'dont run off start of insitu data'
    assert numpy.allclose(analysis.interpolate_to_levels(degen_levels, profile_temperature, [2,4,6])[0], [numpy.nan,40,numpy.nan], equal_nan=True), 'degenerate profile'
    assert numpy.allclose(analysis.interpolate_to_levels(degen_levels, profile_temperature, [2,4,6])[1], 1), 'degenerate profile flagging'

def test_profile_is_empty():
    mock_data_info = [['a', 'pressure', 'b'],[],[]]

    assert helpers.profile_is_empty([[],[],[]], mock_data_info) == True, 'profile empty'
    assert helpers.profile_is_empty([[],[1,2,3],[]], mock_data_info) == True, 'profile empty other than pressure'
    assert helpers.profile_is_empty([[numpy.nan,numpy.nan,numpy.nan],[1,2,3],[]], mock_data_info) == True, 'nans count as empty'
    assert helpers.profile_is_empty([[None,None,None],[1,2,3],[]], mock_data_info) == True, 'Nones count as empty'
    assert helpers.profile_is_empty([[numpy.nan, numpy.nan],[1,2],[10,20]], mock_data_info) == False, 'data should pass even if some vectors are empty'
    assert helpers.profile_is_empty([['xyz', numpy.nan],[1,2],[10,20]], mock_data_info) == False, 'strings count as not empty'
    assert helpers.profile_is_empty([[numpy.nan, 2], [1,2], [None,None]], mock_data_info) == False, 'partially nan vector should pass'

def test_tidy_profile():
    assert analysis.tidy_profile([1,2,3,3,4], [6,7,8,9,10], 0) == ([1,2,4], [6,7,10], 1), 'mask degen neighbors'
    assert analysis.tidy_profile([6,5,4,3],[2,5,3,4], 0) == ([3,4,5,6], [4,3,5,2], 2), 'levels in reverse order'
    assert analysis.tidy_profile([1,2,4,3,5], [6,1,4,2,9], 0) == ([1,2,3,4,5], [6,1,2,4,9], 8), 'levels out of order'

def test_interpolate_all(apiroot, apikey):

    # basics
    p = {'data': [[1,2,3,4,5], [10,20,30,40,50], [100,200,300,400,500]], 'data_info': [['temperature','pressure','salinity'],[],[]]}
    interpolated_profile = analysis.interpolate_all(p, [15,25,35,45])
    assert numpy.allclose(interpolated_profile['data'][0], [1.5,2.5,3.5,4.5]), 'interpolated temperature'
    assert numpy.allclose(interpolated_profile['data'][1], [15,25,35,45]), 'unchanged pressure'
    assert numpy.allclose(interpolated_profile['data'][2], [150,250,350,450]), 'interpolated salinity'

    # on a more realistic profile
    p = helpers.queryProfile('/argo', options={'id':'13857_068', 'data':'pressure,temperature'}, apikey=apikey, apiroot=apiroot)
    interp_p = analysis.interpolate_all(p[0], helpers.rg_levels())
    assert numpy.ma.allequal(interp_p.getvar('temperature')[0:5], numpy.ma.masked_array([None, None, 27.97794242903443, 27.969, 27.969], [True, True, False, False, False]))
    assert 'pressure' in interp_p.variable_names(), 'pressure should still be a variable after interpolation'
    assert numpy.ma.allequal(interp_p.getvar('pressure')[0:5], helpers.rg_levels()[0:5]), 'pressure should be unchanged by interpolation'


def test_queryGrid(apiroot, apikey):
    datagrid = helpers.queryGrid('/grids/rg09', options={'startDate': '2004-01-01T00:00:00Z', 'endDate': '2004-02-01T00:00:00Z', 'data':'rg09_temperature'}, apikey=apikey, apiroot=apiroot)

    assert datagrid.sizes['longitude'] == 20, 'test data has 20 longitude points'
    assert datagrid.sizes['latitude'] == 1, 'test data has 1 latitude point'
    assert numpy.allclose(datagrid['rg09_temperature'].sel(longitude=20.5).data, [-0.033,-0.076,-0.21,-0.593,-1.201,-1.598,-1.663,-1.569,-1.15,-0.603,-0.134,0.262,0.6,0.861,1.057,1.184,1.249,1.259,1.279,1.307,1.315,1.329,1.342,1.349,1.345,1.33,1.309,1.284,1.263,1.245,1.224,1.203,1.175,1.127,1.07,1.013,0.955,0.896,0.843,0.792,0.748,0.7,0.661,0.621,0.584,0.549,0.52,0.489,0.464,0.441,0.415,0.383,0.356,0.309,0.265,0.219,0.175,0.128]), 'should be able to extract expected data'

def test_sort_and_dedupe(apiroot, apikey):
    assert helpers.sort_and_dedupe([5,4,3,2,1]) == [1,2,3,4,5], 'should sort list'
    assert helpers.sort_and_dedupe([1,2,3,4,5]) == [1,2,3,4,5], 'shouldnt mess with already sorted list'
    assert helpers.sort_and_dedupe([1,2,2,3,4]) == [1,2,3,4], 'should remove duplicates'
    assert helpers.sort_and_dedupe([5,5,5,5]) == [5], 'should handle all duplicates'
    assert helpers.sort_and_dedupe([[1,2],[1,2],[2,5],[0,4]]) == [[0,4],[1,2],[2,5]], 'should sort by first element in list of lists'

def test_queryProfile(apiroot, apikey):
    profiles = helpers.queryProfile('/argo', options={'id': '13857_068', 'data':'pressure,temperature'}, apikey=apikey, apiroot=apiroot)

    assert profiles[0].longitude == -26.257, 'longitude should be -26.257'
    assert profiles[0].latitude == 3.427, 'latitude should be 3.427'
    assert profiles[0].timestamp == datetime.datetime(2022, 2, 1, 19, 3, 42, 2000), 'timestamp incorrect'
    assert profiles[0].variable_names() == ('pressure','temperature'), 'variable names incorrect'
    assert numpy.all(profiles[0].getvar('temperature')[0:5] == [28.021,28,27.969,27.969,27.969]), 'temperature data should be correct'
    
def test_build_dataset(apiroot,apikey):
    # on Profile objects:
    profiles = helpers.queryProfile('/cchdo', options={'startDate':'1996-01-01T00:00:00Z', 'endDate':'1997-01-01T00:00:00Z', 'data':'pressure,doxy'}, apikey=apikey, apiroot=apiroot)
    interp_profiles = [analysis.interpolate_all(p, helpers.rg_levels()) for p in profiles]
    ds = helpers.build_dataset(interp_profiles, helpers.rg_levels())
    assert len(interp_profiles) == ds.sizes['nprof']
    assert numpy.allclose(ds.isel(nprof=0)['doxy'].data, interp_profiles[0].getvar('doxy'), equal_nan=True), 'data shouldnt get mangled on conversion to dataset'

    # on raw docs:
    profiles = helpers.query('/cchdo', options={'startDate':'1996-01-01T00:00:00Z', 'endDate':'1997-01-01T00:00:00Z', 'data':'pressure,doxy'}, apikey=apikey, apiroot=apiroot)
    interp_profiles = [analysis.interpolate_all(p, helpers.rg_levels()) for p in profiles]
    ds = helpers.build_dataset(interp_profiles, helpers.rg_levels())
    assert len(interp_profiles) == ds.sizes['nprof']
    assert numpy.allclose(ds.isel(nprof=0)['doxy'].data, helpers.getvar('doxy', interp_profiles[0]), equal_nan=True), 'data shouldnt get mangled on conversion to dataset'

def test_setgetvar(apiroot, apikey):
    p = {'data': [[1,2,3,4,5], [10,20,30,40,50], [100,200,300,400,500]], 'data_info': [['temperature','pressure','salinity'],['units'],[['C','dbar','psu']]]}
    assert helpers.getvar('temperature', p) == [1,2,3,4,5], 'getvar should extract temperature'
    assert helpers.getvar('pressure', p) == [10,20,30,40,50], 'getvar should extract pressure'
    assert helpers.getvar('salinity', p) == [100,200,300,400,500], 'getvar should extract salinity'
    p = helpers.setvar(p, 'doxy', [6,7,8,9,10], ['umol/kg'])
    assert helpers.getvar('doxy', p) == [6,7,8,9,10], 'setvar should have successfully posted doxy'

def test_Profile(apiroot, apikey):
    p = helpers.query('/argo', options={'id': '13857_068', 'data':'pressure,temperature'}, apikey=apikey, apiroot=apiroot)[0]
    p = helpers.Profile(p)
    assert p.id == '13857_068', 'Profile should have correct id'
    assert p.longitude == -26.257, 'Profile should have correct longitude'
    assert p.latitude == 3.427, 'Profile should have correct latitude'
    assert p.timestamp == datetime.datetime(2022, 2, 1, 19, 3, 42, 2000), 'Profile should have correct timestamp'
    assert numpy.allclose(p.getvar('pressure')[0:5], [11.9, 17, 22.1, 27.200001, 32.299999]), 'getvar should extract pressure'
    assert numpy.allclose(p.getvar('temperature')[0:5], [28.021, 28, 27.969, 27.969, 27.969]), 'getvar should extract temperature'
    p.setvar('salinity', [100,200,300,400,500])
    assert numpy.allclose(p.getvar('salinity'), [100,200,300,400,500]), 'setvar should have successfully posted salinity'

def test_MLD_estimate(apiroot, apikey):
    x = [0,1,2,3,4,5,6,7]
    y = [6.25,2.25,0.25,0.25,2.25,6.25,12.25,20.25]

    root = analysis.MLD_estimate(x, y, threshold_delta=0.03, reference_pressure=3)
    pchip = scipy.interpolate.PchipInterpolator(x, y, extrapolate=False)
    assert numpy.isclose(pchip(root)[0], 0.28), 'MLD should be inverting pchip at the right point'

def test_MLD_mask(apiroot, apikey):
    x = [0,1,2,3,4,5,6,7]
    y = numpy.ma.masked_array([6.25,2.25,0.25,0.25,2.25,6.25,12.25,20.25], [False, False, False, False, False, False, False, True])

    root = analysis.MLD_estimate(x, y, threshold_delta=0.03, reference_pressure=3)
    pchip = scipy.interpolate.PchipInterpolator(x, y, extrapolate=False)
    assert numpy.isclose(pchip(root)[0], 0.28), 'MLD shouldnt be thrown off by a masked value far away'

def test_MLD_no_reference_value(apiroot, apikey):
    # profile starts deeper than the default 10 dbar reference pressure
    x = [12,20,30,40,50,60,70,80,100]
    y = [25.0,25.0,25.0,25.0,25.0,25.1,25.2,25.3,25.5]

    root, flag = analysis.MLD_estimate(x, y, threshold_delta=0.03)
    assert root is None, 'MLD should be None when there is no data at the reference pressure'
    assert flag == 32, 'MLD should flag 32 when there is no data at the reference pressure'

    # same profile is fine if the reference pressure is inside the measured range
    root, flag = analysis.MLD_estimate(x, y, threshold_delta=0.03, reference_pressure=12)
    assert 50 < root < 60, 'MLD should be found when the reference pressure is inside the measured range'
    assert flag == 0, 'MLD should not flag a clean profile'

def test_MLD_no_crossing_keeps_flags(apiroot, apikey):
    # levels in reverse order (flag 2), constant variable so no threshold crossing (flag 512)
    x = [100,80,60,40,20,10,2]
    y = [25.0,25.0,25.0,25.0,25.0,25.0,25.0]

    root, flag = analysis.MLD_estimate(x, y, threshold_delta=0.03)
    assert root is None, 'MLD should be None when there is no threshold crossing'
    assert flag == 2 | 512, 'MLD should keep flags from tidying the profile when there is no threshold crossing'

def test_AOU_estimate(apiroot, apikey):
    SA = [34.7118, 34.8915, 35.0256, 34.8472, 34.7366, 34.7324]
    CT = [28.8099, 28.4392, 22.7862, 10.2262, 6.8272, 4.3236]
    p =  [10, 50, 125, 250, 600, 1000]
    lat =  [4, 4, 4, 4, 4, 4]
    long = [188, 188, 188, 188, 188, 188]
    
    potential_temperature = gsw.pt_from_CT(SA, CT)
    salinity = gsw.SP_from_SA(SA, p, long, lat)
    density = gsw.rho(SA, CT, p)
    oxygen = [0,0,0,0,0,0]

    ref, _ = analysis.AOU_estimate(SA, CT, p, long, lat, oxygen)

    # simple stationary test
    o2sol = gsw.O2sol(SA, CT, p, long, lat)
    O2_eq_umol_per_kg = o2sol * gsw.rho(SA, CT, p) / 1000

    assert numpy.allclose(ref, O2_eq_umol_per_kg)

def test_regional_mean_area_constant():
    lat = [0, 30, 60]
    lon = [10, 20]
    data = numpy.full((3, 2), 5.0)

    ds = xarray.Dataset(
        {"temp": (("latitude", "longitude"), data)},
        coords={"latitude": lat, "longitude": lon},
    )

    out = analysis.regional_mean(ds, form="area")
    assert numpy.isclose(out["temp"].item(), 5.0)


def test_regional_mean_area_manual():
    lat = numpy.array([0.0, 60.0])
    lon = numpy.array([0.0, 1.0])

    ds = xarray.Dataset(
        {"temp": (("latitude", "longitude"), numpy.array([[10.0, 11.0], [20.0, 21.0]]))},
        coords={"latitude": lat, "longitude": lon},
    )

    out = analysis.regional_mean(ds, form="area")

    weights = numpy.cos(numpy.deg2rad(lat))
    expected = (10.0 * weights[0] + 11.0 * weights[0] + 20.0 * weights[1] + 21.0 * weights[1]) / (2*weights[0] + 2*weights[1])

    assert numpy.isclose(out["temp"].item(), expected)


def test_regional_mean_meridional():
    lat = numpy.array([0.0, 60.0])
    lon = numpy.array([0.0, 1.0])

    ds = xarray.Dataset(
        {"temp": (("latitude", "longitude"), numpy.array([[10.0, 100.0], [20.0, 200.0]]))},
        coords={"latitude": lat, "longitude": lon},
    )

    out = analysis.regional_mean(ds, form="meridional")

    weights = numpy.cos(numpy.deg2rad(lat))
    expected = numpy.array([
        (10.0 * weights[0] + 20.0 * weights[1]) / (weights[0] + weights[1]),
        (100.0 * weights[0] + 200.0 * weights[1]) / (weights[0] + weights[1]),
    ])

    assert out["temp"].dims == ("longitude",)
    assert numpy.allclose(out["temp"].values, expected)


def test_regional_mean_zonal():
    lat = numpy.array([0.0, 60.0])
    lon = numpy.array([0.0, 1.0])

    ds = xarray.Dataset(
        {"temp": (("latitude", "longitude"), numpy.array([[10.0, 30.0], [20.0, 40.0]]))},
        coords={"latitude": lat, "longitude": lon},
    )

    out = analysis.regional_mean(ds, form="zonal")

    expected = numpy.array([20.0, 30.0]) # no weights since we're averaging inside individual latitude bands

    assert out["temp"].dims == ("latitude",)
    assert numpy.allclose(out["temp"].values, expected)


def test_regional_mean_multiple_variables():
    lat = [0.0, 60.0]
    lon = [0.0, 1.0]

    ds = xarray.Dataset(
        {
            "temp": (("latitude", "longitude"), numpy.array([[1.0, 2.0], [3.0, 4.0]])),
            "salt": (("latitude", "longitude"), numpy.array([[10.0, 11.0], [30.0, 31.0]])),
        },
        coords={"latitude": lat, "longitude": lon},
    )

    out = analysis.regional_mean(ds, form="area")

    weights = numpy.cos(numpy.deg2rad(lat))
    expected_temp = (1.0 * weights[0] + 2.0 * weights[0] + 3.0 * weights[1] + 4.0 * weights[1]) / (2*weights[0] + 2*weights[1])
    expected_salt = (10.0 * weights[0] + 11.0 * weights[0] + 30.0 * weights[1] + 31.0 * weights[1]) / (2*weights[0] + 2*weights[1])

    assert numpy.isclose(out["temp"].item(), expected_temp)
    assert numpy.isclose(out["salt"].item(), expected_salt)

# ---------------------------------------------------------------------------
# analysis.bin_profiles
# ---------------------------------------------------------------------------

def _make_profile(pid, lon, lat, values, varname='temperature', nlevels=None, timestamp=None):
    '''
    Build a minimal helpers.Profile at (lon, lat) carrying <values> under <varname>.
    <values> may be None to produce a profile that lacks <varname> entirely
    (it will carry only 'pressure'), in which case <nlevels> sets the pressure length.
    <timestamp>, if given, is an ISO string attached as the profile's timestamp.
    '''
    if values is None:
        n = nlevels
        data = [list(range(n))]
        names = ['pressure']
    else:
        n = len(values)
        data = [list(values), list(range(n))]
        names = [varname, 'pressure']
    doc = {
        '_id': pid,
        'geolocation': {'type': 'Point', 'coordinates': [lon, lat]},
        'data': data,
        'data_info': [names, [], []],
    }
    if timestamp is not None:
        doc['timestamp'] = timestamp
    return helpers.Profile(doc, meta={})


def test_bin_profiles_nonsquare_tiling():
    # 2 lat bins of 10 degrees by 2 lon bins of 15 degrees, tiling (0,20) x (100,130)
    levels = [0, 10, 20]
    profiles = [
        _make_profile('sw', 102, 2, [1, 2, 3]),        # lat bin 0, lon bin 0
        _make_profile('ne_a', 125, 15, [10, 20, 30]),  # lat bin 1, lon bin 1
        _make_profile('ne_b', 128, 19, [20, 40, 60]),  # lat bin 1, lon bin 1
        _make_profile('nw', 110, 12, [5, 5, 5]),       # lat bin 1, lon bin 0
        # lat bin 0, lon bin 1 is deliberately left empty
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=10, lon_bin=15, lat_range=(0, 20), lon_range=(100, 130))

    assert isinstance(ds, xarray.Dataset), 'should return an xarray Dataset'
    assert ds['temperature'].dims == ('latitude', 'longitude', 'level'), 'variable dims should be (latitude, longitude, level)'
    assert ds['n_profiles'].dims == ('latitude', 'longitude'), 'n_profiles dims should be (latitude, longitude)'
    assert ds['temperature'].shape == (2, 2, 3), 'non-square bins should give a 2x2 grid over 3 levels'
    assert numpy.allclose(ds['latitude'].data, [5, 15]), 'latitude bin centers'
    assert numpy.allclose(ds['longitude'].data, [107.5, 122.5]), 'longitude bin centers'
    assert numpy.allclose(ds['level'].data, levels), 'levels should pass through as a coordinate'

    assert numpy.allclose(ds['temperature'].sel(latitude=5, longitude=107.5).data, [1, 2, 3]), 'single-profile cell should equal that profile'
    assert numpy.allclose(ds['temperature'].sel(latitude=15, longitude=122.5).data, [15, 30, 45]), 'two-profile cell should be the levelwise mean'
    assert numpy.allclose(ds['temperature'].sel(latitude=15, longitude=107.5).data, [5, 5, 5]), 'single-profile cell should equal that profile'
    assert numpy.all(numpy.isnan(ds['temperature'].sel(latitude=5, longitude=122.5).data)), 'empty cell should be NaN at every level'

    assert numpy.array_equal(ds['n_profiles'].data, [[1, 0], [1, 2]]), 'profile counts per cell'
    assert ds['n_profiles'].data.sum() == len(profiles), 'with non-overlapping bins every in-range profile is counted exactly once'


def test_bin_profiles_section():
    # docstring example: one 10-degree latitude bin spanning (-5, 5) gives an equatorial longitude-depth section
    levels = [0, 100]
    profiles = [
        _make_profile('a', 0.5, -4.9, [1, 1]),
        _make_profile('b', 0.7, 4.9, [3, 3]),
        _make_profile('c', 1.5, 0.0, [7, 7]),
        _make_profile('d', 2.5, 6.0, [100, 100]),   # north of the section, ignored
        _make_profile('e', 2.5, -5.5, [100, 100]),  # south of the section, ignored
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=10, lon_bin=1, lat_range=(-5, 5), lon_range=(0, 3))

    assert ds.sizes['latitude'] == 1, 'a section has exactly one latitude bin'
    assert numpy.isclose(ds['latitude'].item(), 0), 'section latitude center'
    assert numpy.allclose(ds['longitude'].data, [0.5, 1.5, 2.5]), 'three 1-degree longitude bins'
    assert numpy.array_equal(ds['n_profiles'].data, [[2, 1, 0]]), 'out-of-range latitudes should be excluded'
    assert numpy.allclose(ds['temperature'].isel(latitude=0, longitude=0).data, [2, 2]), 'mean across the section bin'
    assert numpy.allclose(ds['temperature'].isel(latitude=0, longitude=1).data, [7, 7])
    assert numpy.all(numpy.isnan(ds['temperature'].isel(latitude=0, longitude=2).data))

    # docstring example verbatim: lon_range=None with lon_bin=1 gives 360 longitude bins
    ds = analysis.bin_profiles(profiles, levels, lat_bin=10, lon_bin=1, lat_range=(-5, 5), lon_range=None)
    assert ds['temperature'].shape == (1, 360, 2), 'section over the full globe'
    assert numpy.allclose(ds['longitude'].data, numpy.arange(0.5, 360, 1)), 'global 1-degree longitude centers'

    # a meridional section works the same way with the roles reversed
    ds = analysis.bin_profiles(profiles, levels, lat_bin=5, lon_bin=3, lat_range=(-10, 10), lon_range=(0, 3))
    assert ds['temperature'].shape == (4, 1, 2), 'meridional section: 4 lat bins, 1 lon bin'
    assert numpy.isclose(ds['longitude'].item(), 1.5)
    assert numpy.array_equal(ds['n_profiles'].data[:, 0], [1, 1, 2, 1]), 'profiles at -5.5 / -4.9 / 0.0,4.9 / 6.0'


def test_bin_profiles_overlapping():
    # docstring example: lon_bin=0.5, lon_step=0.25 gives 0.5-degree bins every 0.25 degrees
    levels = [0]
    profiles = [
        _make_profile('a', 0.4, 0.5, [1]),   # in [0,0.5) and [0.25,0.75), not [0.5,1)
        _make_profile('b', 0.9, 0.5, [3]),   # only in [0.5,1)
        _make_profile('c', 0.1, 0.5, [5]),   # only in [0,0.5)
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=0.5, lon_step=0.25, lat_range=(0, 1), lon_range=(0, 1))

    assert numpy.allclose(ds['longitude'].data, [0.25, 0.5, 0.75]), 'overlapping bins: centers every lon_step'
    assert numpy.array_equal(ds['n_profiles'].data, [[2, 1, 1]]), 'a profile in the overlap region is counted in both bins'
    assert ds['n_profiles'].data.sum() > len(profiles), 'overlapping bins count some profiles more than once'
    assert numpy.allclose(ds['temperature'].data[0, :, 0], [3, 1, 3]), 'means per overlapping bin'
    assert ds.attrs['lon_step'] == 0.25 and ds.attrs['lon_bin'] == 0.5, 'bin and step recorded in attrs'
    assert ds.attrs['lat_step'] == 1, 'unspecified step defaults to bin width'

    # overlap in latitude as well
    ds = analysis.bin_profiles(profiles, levels, lat_bin=1, lat_step=0.5, lon_bin=1, lat_range=(0, 2), lon_range=(0, 1))
    assert numpy.allclose(ds['latitude'].data, [0.5, 1.0, 1.5]), 'overlapping latitude bins'
    assert numpy.array_equal(ds['n_profiles'].data[:, 0], [3, 3, 0]), 'lat 0.5 is in [0,1) and [0.5,1.5) but not [1,2]'

    # step equal to bin is just the default tiling
    ds_default = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=0.5, lat_range=(0, 1), lon_range=(0, 1))
    ds_explicit = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=0.5, lon_step=0.5, lat_range=(0, 1), lon_range=(0, 1))
    assert ds_default.identical(ds_explicit), 'lon_step=lon_bin should match the default'


def test_bin_profiles_default_domain():
    # lat_range / lon_range None -> -90..90 and 0..360
    levels = [0]
    profiles = [
        _make_profile('neg_lon', -90, 45, [1]),  # -90 -> 270
        _make_profile('pos_lon', 90, -45, [2]),
        _make_profile('north_pole', 10, 90, [3]),   # exactly +90 must not be lost
        _make_profile('south_pole', 10, -90, [4]),  # exactly -90 is the first bin's low edge
        _make_profile('lon360', 360, 10, [5]),      # 360 is represented as 0
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=90, lon_bin=180)

    assert numpy.allclose(ds['latitude'].data, [-45, 45]), 'default latitude domain is -90..90'
    assert numpy.allclose(ds['longitude'].data, [90, 270]), 'default longitude domain is 0..360'
    assert ds.attrs['lat_range'] == (-90, 90) and ds.attrs['lon_range'] == (0, 360), 'resolved ranges recorded in attrs'
    assert ds['n_profiles'].data.sum() == len(profiles), 'every profile on the globe lands in some cell'
    assert ds['n_profiles'].sel(latitude=45, longitude=270).item() == 1, 'negative longitude wrapped to 0..360'
    assert ds['n_profiles'].sel(latitude=45, longitude=90).item() == 2, 'north pole profile and lon=360 profile'
    assert numpy.isclose(ds['temperature'].sel(latitude=45, longitude=90).item(), 4), 'mean of lat=90 (3) and lon=360 (5) profiles'
    assert ds['n_profiles'].sel(latitude=-45, longitude=90).item() == 2, 'south pole profile and lat=-45 profile'

    # explicit full-globe ranges are accepted in either convention
    ds_0360 = analysis.bin_profiles(profiles, levels, lat_bin=90, lon_bin=180, lon_range=(0, 360))
    assert ds_0360.identical(ds), 'lon_range=(0,360) is the same as the default'
    ds_pm180 = analysis.bin_profiles(profiles, levels, lat_bin=90, lon_bin=180, lon_range=(-180, 180))
    assert ds_pm180['n_profiles'].data.sum() == len(profiles), '(-180,180) covers the globe'
    assert set(numpy.round(ds_pm180['longitude'].data, 6)) == {90.0, 270.0}, '(-180,180) centers presented in 0..360'
    assert ds_pm180['n_profiles'].sel(longitude=270).sum().item() == 1 and ds_pm180['n_profiles'].sel(longitude=90).sum().item() == 4

    # the whole globe can be a single bin
    ds_one = analysis.bin_profiles(profiles, levels, lat_bin=180, lon_bin=360)
    assert ds_one['temperature'].shape == (1, 1, 1)
    assert ds_one['n_profiles'].item() == len(profiles)
    assert numpy.isclose(ds_one['temperature'].item(), 3), 'global mean of 1..5'


def test_bin_profiles_dateline():
    # docstring: lon_range=(350, 20) is allowed; internally 350..380
    levels = [0]
    profiles = [
        _make_profile('a', 355, 0, [1]),
        _make_profile('b', -5, 0, [3]),     # also 355
        _make_profile('c', 5, 0, [5]),      # 365 unwrapped
        _make_profile('d', 15, 0, [7]),     # 375 unwrapped
        _make_profile('e', 25, 0, [100]),   # outside
        _make_profile('f', 349.9, 0, [100]),# outside
        _make_profile('g', 350, 0, [9]),    # exactly on the low edge, included
        _make_profile('h', 20, 0, [100]),   # exactly on the high edge, excluded (half-open)
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=2, lon_bin=10, lat_range=(-1, 1), lon_range=(350, 20))

    assert numpy.allclose(ds['longitude'].data, [355, 5, 15]), 'centers presented in 0..360 even across the seam'
    assert ds.attrs['lon_range'] == (350, 380), 'attrs record the unwrapped internal range'
    assert numpy.array_equal(ds['n_profiles'].data, [[3, 1, 1]]), 'a, b, g in the first bin; c; d'
    assert numpy.allclose(ds['temperature'].data[0, :, 0], [13 / 3, 5, 7])

    # the same region expressed with a negative start
    ds2 = analysis.bin_profiles(profiles, levels, lat_bin=2, lon_bin=10, lat_range=(-1, 1), lon_range=(-10, 20))
    assert ds2.identical(ds), '(-10, 20) is the same region as (350, 20)'

    # overlapping bins across the dateline
    ds3 = analysis.bin_profiles(profiles, levels, lat_bin=2, lon_bin=10, lon_step=5, lat_range=(-1, 1), lon_range=(350, 20))
    assert numpy.allclose(ds3['longitude'].data, [355, 0, 5, 10, 15])
    # unwrapped bins: [350,360) a,b,g; [355,365) a,b; [360,370) c; [365,375) c; [370,380) d
    assert numpy.array_equal(ds3['n_profiles'].data, [[3, 2, 1, 1, 1]]), 'overlapping bins straddling the seam'


def test_bin_profiles_edges_half_open():
    # bins are [low, high) except the final latitude bin, which also includes its upper edge
    levels = [0]
    profiles = [
        _make_profile('lat_edge', 0.5, 10, [1]),   # interior lat edge -> upper bin
        _make_profile('lon_edge', 10, 0.5, [1]),   # interior lon edge -> upper bin
        _make_profile('lat_max', 0.5, 20, [1]),    # top of range -> included in last lat bin
        _make_profile('lon_max', 20, 0.5, [1]),    # end of lon range -> excluded
        _make_profile('origin', 0, 0, [1]),        # low corner -> included
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=10, lon_bin=10, lat_range=(0, 20), lon_range=(0, 20))

    assert ds['n_profiles'].sel(latitude=5, longitude=5).item() == 1, 'origin'
    assert ds['n_profiles'].sel(latitude=15, longitude=5).item() == 2, 'lat_edge and lat_max'
    assert ds['n_profiles'].sel(latitude=5, longitude=15).item() == 1, 'lon_edge'
    assert ds['n_profiles'].sel(latitude=15, longitude=15).item() == 0
    assert ds['n_profiles'].data.sum() == 4, 'lon_max is excluded because longitude stays half-open'

    # lat_max is only kept because it is the last bin: with a taller range it moves up a bin
    ds = analysis.bin_profiles(profiles, levels, lat_bin=10, lon_bin=10, lat_range=(0, 30), lon_range=(0, 20))
    assert ds['n_profiles'].sel(latitude=25, longitude=5).item() == 1, 'lat=20 is now an interior edge -> upper bin'
    assert ds['n_profiles'].sel(latitude=15, longitude=5).item() == 1


def test_bin_profiles_missing_data():
    levels = [0, 10, 20]
    profiles = [
        _make_profile('good', 5, 5, [1, 2, 3]),
        _make_profile('partial', 5, 5, [3, numpy.nan, numpy.nan]),
        _make_profile('all_nan', 5, 5, [numpy.nan, numpy.nan, numpy.nan]),
        _make_profile('novar', 5, 5, None, nlevels=3),  # lacks 'temperature' entirely
        _make_profile('deep_nan_only', 15, 5, [numpy.nan, numpy.nan, 8]),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        ds = analysis.bin_profiles(profiles, levels, lat_bin=10, lon_bin=10, lat_range=(0, 10), lon_range=(0, 20))

    assert ds['n_profiles'].sel(longitude=5).item() == 2, 'all-NaN and missing-variable profiles are not counted'
    assert numpy.allclose(ds['temperature'].sel(longitude=5).data, [2, 2, 3]), 'nanmean per level ignores the partial NaNs'
    assert ds['n_profiles'].sel(longitude=15).item() == 1
    assert numpy.allclose(ds['temperature'].sel(longitude=15).data, [numpy.nan, numpy.nan, 8], equal_nan=True), 'levels NaN for every profile in a populated cell stay NaN, without warning'

    # a cell that only receives unusable profiles is empty
    ds = analysis.bin_profiles(profiles[2:4], levels, lat_bin=10, lon_bin=10, lat_range=(0, 10), lon_range=(0, 10))
    assert ds['n_profiles'].item() == 0
    assert numpy.all(numpy.isnan(ds['temperature'].data))

    # no profiles at all
    ds = analysis.bin_profiles([], levels, lat_bin=10, lon_bin=10, lat_range=(0, 20), lon_range=(0, 20))
    assert ds['temperature'].shape == (2, 2, 3)
    assert numpy.all(numpy.isnan(ds['temperature'].data)) and numpy.all(ds['n_profiles'].data == 0)

    # wrong number of levels is an error naming the profile
    bad = [_make_profile('short', 5, 5, [1, 2])]
    with pytest.raises(ValueError, match='short'):
        analysis.bin_profiles(bad, levels, lat_bin=10, lon_bin=10, lat_range=(0, 10), lon_range=(0, 10))


def test_bin_profiles_varname():
    levels = [0, 1]
    profiles = [
        _make_profile('s1', 5, 5, [34, 35], varname='salinity'),
        _make_profile('s2', 5, 5, [36, 37], varname='salinity'),
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=10, lon_bin=10, lat_range=(0, 10), lon_range=(0, 10), varname='salinity')
    assert 'salinity' in ds and 'temperature' not in ds, 'output variable is named after varname'
    assert numpy.allclose(ds['salinity'].data[0, 0], [35, 36])
    assert ds['n_profiles'].item() == 2

    # asking for a variable none of the profiles carry yields an empty grid, not an error
    ds = analysis.bin_profiles(profiles, levels, lat_bin=10, lon_bin=10, lat_range=(0, 10), lon_range=(0, 10), varname='temperature')
    assert ds['n_profiles'].item() == 0 and numpy.all(numpy.isnan(ds['temperature'].data))


def test_bin_profiles_fit_and_float():
    # bins must fit the range exactly; fitting is judged with a tolerance so 0.1-degree bins work
    levels = [0]
    ds = analysis.bin_profiles([], levels, lat_bin=0.1, lon_bin=0.1, lat_range=(0, 1), lon_range=(0, 1))
    assert ds['temperature'].shape == (10, 10, 1), 'ten 0.1-degree bins across a 1-degree range'
    assert numpy.allclose(ds['latitude'].data, numpy.arange(0.05, 1, 0.1))

    ds = analysis.bin_profiles([], levels, lat_bin=1, lon_bin=1)
    assert ds['temperature'].shape == (180, 360, 1), 'global 1-degree grid'

    # not an integer number of bins
    with pytest.raises(ValueError, match='do not fit'):
        analysis.bin_profiles([], levels, lat_bin=7, lon_bin=10, lat_range=(0, 20), lon_range=(0, 20))
    with pytest.raises(ValueError, match='do not fit'):
        analysis.bin_profiles([], levels, lat_bin=10, lon_bin=7, lat_range=(0, 20), lon_range=(0, 20))
    # overlapping bins whose step doesn't land the last bin on the range maximum
    with pytest.raises(ValueError, match='do not fit'):
        analysis.bin_profiles([], levels, lat_bin=1, lon_bin=0.5, lon_step=0.3, lat_range=(0, 1), lon_range=(0, 1))
    # bin wider than the range
    with pytest.raises(ValueError, match='wider than'):
        analysis.bin_profiles([], levels, lat_bin=30, lon_bin=10, lat_range=(0, 20), lon_range=(0, 20))
    with pytest.raises(ValueError, match='wider than'):
        analysis.bin_profiles([], levels, lat_bin=10, lon_bin=30, lat_range=(0, 20), lon_range=(0, 20))

    # the output coordinates always have the first low edge on the range min and last high edge on the range max
    ds = analysis.bin_profiles([], levels, lat_bin=3, lat_step=1, lon_bin=4, lon_step=2, lat_range=(-6, 6), lon_range=(100, 120))
    assert numpy.isclose(ds['latitude'].data[0] - 1.5, -6) and numpy.isclose(ds['latitude'].data[-1] + 1.5, 6)
    assert numpy.isclose(ds['longitude'].data[0] - 2, 100) and numpy.isclose(ds['longitude'].data[-1] + 2, 120)
    assert numpy.allclose(numpy.diff(ds['latitude'].data), 1) and numpy.allclose(numpy.diff(ds['longitude'].data), 2), 'centers spaced by step'


def test_bin_profiles_validation():
    levels = [0]
    ok = dict(lat_bin=10, lon_bin=10, lat_range=(0, 20), lon_range=(0, 20))

    def call(**overrides):
        return analysis.bin_profiles([], levels, **{**ok, **overrides})

    # bin widths
    with pytest.raises(ValueError, match='lat_bin must be positive'):
        call(lat_bin=0)
    with pytest.raises(ValueError, match='lon_bin must be positive'):
        call(lon_bin=-1)
    with pytest.raises(ValueError, match='lat_bin cannot exceed 180'):
        call(lat_bin=181)
    with pytest.raises(ValueError, match='lon_bin cannot exceed 360'):
        call(lon_bin=361)

    # steps
    with pytest.raises(ValueError, match='lat_step must be positive'):
        call(lat_step=0)
    with pytest.raises(ValueError, match='lon_step must be positive'):
        call(lon_step=-0.5)
    with pytest.raises(ValueError, match='lat_step cannot exceed lat_bin'):
        call(lat_step=11)
    with pytest.raises(ValueError, match='lon_step cannot exceed lon_bin'):
        call(lon_step=11)

    # latitude range
    with pytest.raises(ValueError, match='lat_range must be'):
        call(lat_range=(0, 10, 20))
    with pytest.raises(ValueError, match='-90 <= min < max <= 90'):
        call(lat_range=(20, 0))
    with pytest.raises(ValueError, match='-90 <= min < max <= 90'):
        call(lat_range=(10, 10))
    with pytest.raises(ValueError, match='-90 <= min < max <= 90'):
        call(lat_range=(-100, 0), lat_bin=100)
    with pytest.raises(ValueError, match='-90 <= min < max <= 90'):
        call(lat_range=(0, 91), lat_bin=91)

    # longitude range
    with pytest.raises(ValueError, match='lon_range must be'):
        call(lon_range=(0,))
    with pytest.raises(ValueError, match='zero width'):
        call(lon_range=(10, 10))
    with pytest.raises(ValueError, match='more than 360'):
        call(lon_range=(0, 400), lon_bin=10)
    with pytest.raises(ValueError, match='more than 360'):
        call(lon_range=(400, 0), lon_bin=10)
    # a reversed partial range isn't an error: it's the complementary dateline-crossing range
    ds = call(lon_range=(20, 0), lon_bin=10)
    assert ds.sizes['longitude'] == 34, '(20, 0) spans 340 degrees the long way round'
    assert numpy.isclose(ds['longitude'].data[0], 25) and numpy.isclose(ds['longitude'].data[-1], 355)


def test_bin_profiles_time_fixed_width():
    # two 30-day bins over an explicit 60-day range; one 1x1 spatial cell
    levels = [0, 10]
    profiles = [
        _make_profile('a', 0.5, 0.5, [1, 1], timestamp='2020-01-01T00:00:00Z'),   # bin 0, on the range minimum
        _make_profile('b', 0.5, 0.5, [3, 3], timestamp='2020-01-20T12:00:00Z'),   # bin 0
        _make_profile('c', 0.5, 0.5, [10, 10], timestamp='2020-01-31T00:00:00Z'), # bin 1, exactly on the interior edge -> upper bin
        _make_profile('d', 0.5, 0.5, [20, 20], timestamp='2020-03-01T00:00:00Z'), # bin 1, exactly on the range maximum (closed on top)
        _make_profile('e', 0.5, 0.5, [99, 99], timestamp='2019-12-31T23:59:59Z'), # before the range, ignored
        _make_profile('f', 0.5, 0.5, [99, 99], timestamp='2020-03-01T00:00:01Z'), # after the range, ignored
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                               time_bin='30D', time_range=('2020-01-01', '2020-03-01'))

    assert ds['temperature'].dims == ('time', 'latitude', 'longitude', 'level'), 'time should be the leading dimension'
    assert ds['n_profiles'].dims == ('time', 'latitude', 'longitude')
    assert ds['time_bnds'].dims == ('time', 'bnds')
    assert ds.sizes['time'] == 2, '60 days / 30-day bins = 2 bins'
    assert ds['time'].dtype.kind == 'M', 'time coordinate should be datetime64'
    assert numpy.array_equal(ds['time'].data, numpy.array(['2020-01-16', '2020-02-15'], dtype='datetime64[ns]')), 'time coordinate is the bin center'
    assert numpy.array_equal(ds['time_bnds'].data[:, 0], numpy.array(['2020-01-01', '2020-01-31'], dtype='datetime64[ns]')), 'low edges'
    assert numpy.array_equal(ds['time_bnds'].data[:, 1], numpy.array(['2020-01-31', '2020-03-01'], dtype='datetime64[ns]')), 'high edges'

    assert numpy.array_equal(ds['n_profiles'].data[:, 0, 0], [2, 2]), 'profile counts per time bin'
    assert numpy.allclose(ds['temperature'].data[0, 0, 0], [2, 2]), 'first bin is the mean of a and b'
    assert numpy.allclose(ds['temperature'].data[1, 0, 0], [15, 15]), 'second bin is the mean of c and d'

    assert ds.attrs['time_bin'] == '30 days 00:00:00' and ds.attrs['time_step'] == '30 days 00:00:00'
    assert ds.attrs['time_range_start'] == '2020-01-01 00:00:00' and ds.attrs['time_range_end'] == '2020-03-01 00:00:00'

    # pandas.Timedelta and the 'D' alias are accepted too, and give the same answer
    ds2 = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                                time_bin=pandas.Timedelta(days=30), time_range=('2020-01-01', '2020-03-01'))
    assert ds2.identical(ds)

    # default time_range: first bin anchored at the earliest profile, bins added until the latest is covered;
    # d sits exactly 60 days in, i.e. on a bin edge, so it opens a third bin rather than closing the second
    ds3 = analysis.bin_profiles(profiles[:4], levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1), time_bin='30D')
    assert ds3.sizes['time'] == 3
    assert ds3['time_bnds'].data[0, 0] == numpy.datetime64('2020-01-01', 'ns')
    assert ds3['time_bnds'].data[-1, 0] == numpy.datetime64('2020-03-01', 'ns') and ds3['time_bnds'].data[-1, 1] == numpy.datetime64('2020-03-31', 'ns')
    assert numpy.array_equal(ds3['n_profiles'].data[:, 0, 0], [2, 1, 1]), 'every profile lands in exactly one non-overlapping bin'
    # ... whereas a latest profile strictly inside the last bin does not add one
    ds3b = analysis.bin_profiles(profiles[:3], levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1), time_bin='30D')
    assert ds3b.sizes['time'] == 2 and numpy.array_equal(ds3b['n_profiles'].data[:, 0, 0], [2, 1])

    # no-time call is unchanged: no time dimension, no time_bnds, no time attrs
    ds4 = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1))
    assert 'time' not in ds4.dims and 'time_bnds' not in ds4 and 'time_bin' not in ds4.attrs
    assert ds4['temperature'].dims == ('latitude', 'longitude', 'level')
    assert ds4['n_profiles'].data.sum() == 6, 'without time binning every profile counts regardless of timestamp'


def test_bin_profiles_time_calendar():
    # calendar months: unequal widths, snapped to month boundaries when time_range is None
    levels = [0]
    profiles = [
        _make_profile('jan_a', 0.5, 0.5, [1], timestamp='2020-01-15T00:00:00Z'),
        _make_profile('jan_b', 0.5, 0.5, [3], timestamp='2020-01-31T23:59:59Z'),
        _make_profile('feb', 0.5, 0.5, [10], timestamp='2020-02-01T00:00:00Z'),   # first instant of Feb belongs to Feb
        _make_profile('mar', 0.5, 0.5, [20], timestamp='2020-03-20T00:00:00Z'),
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1), time_bin='MS')

    assert ds.sizes['time'] == 3, 'Jan, Feb, Mar 2020'
    assert numpy.array_equal(ds['time_bnds'].data[:, 0], numpy.array(['2020-01-01', '2020-02-01', '2020-03-01'], dtype='datetime64[ns]'))
    assert numpy.array_equal(ds['time_bnds'].data[:, 1], numpy.array(['2020-02-01', '2020-03-01', '2020-04-01'], dtype='datetime64[ns]'))
    widths = (ds['time_bnds'].data[:, 1] - ds['time_bnds'].data[:, 0]) / numpy.timedelta64(1, 'D')
    assert numpy.array_equal(widths, [31, 29, 31]), 'calendar bins have calendar widths (2020 is a leap year)'
    assert numpy.array_equal(ds['n_profiles'].data[:, 0, 0], [2, 1, 1])
    assert numpy.allclose(ds['temperature'].data[:, 0, 0, 0], [2, 10, 20])
    assert ds.attrs['time_bin'] == 'MS'

    # explicit aligned range, including empty months
    ds2 = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                                time_bin='MS', time_range=('2019-12-01', '2020-05-01'))
    assert ds2.sizes['time'] == 5
    assert numpy.array_equal(ds2['n_profiles'].data[:, 0, 0], [0, 2, 1, 1, 0])
    assert numpy.all(numpy.isnan(ds2['temperature'].data[[0, 4], 0, 0, 0])), 'empty months are NaN'

    # seasons and years
    ds3 = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                                time_bin='3MS', time_range=('2020-01-01', '2020-07-01'))
    assert ds3.sizes['time'] == 2 and numpy.array_equal(ds3['n_profiles'].data[:, 0, 0], [4, 0])
    ds4 = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1), time_bin='YS')
    assert ds4.sizes['time'] == 1 and ds4['n_profiles'].data.sum() == 4
    assert ds4['time_bnds'].data[0, 0] == numpy.datetime64('2020-01-01', 'ns') and ds4['time_bnds'].data[0, 1] == numpy.datetime64('2021-01-01', 'ns')

    # default range with multi-period bins stays on the lattice set by the first edge:
    # Jan 15 .. Mar 20 is one quarter starting Jan 1, not Jan 1 .. Apr 1 chopped into something else
    ds5 = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1), time_bin='3MS')
    assert ds5.sizes['time'] == 1 and ds5['n_profiles'].data.sum() == 4
    assert ds5['time_bnds'].data[0, 1] == numpy.datetime64('2020-04-01', 'ns')
    ds6 = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1), time_bin='QS-DEC')
    assert ds6.sizes['time'] == 2, 'DJF and MAM'
    assert ds6['time_bnds'].data[0, 0] == numpy.datetime64('2019-12-01', 'ns') and ds6['time_bnds'].data[-1, 1] == numpy.datetime64('2020-06-01', 'ns')
    assert numpy.array_equal(ds6['n_profiles'].data[:, 0, 0], [3, 1])
    # a latest profile sitting exactly on a boundary opens a new bin rather than being folded into the previous one
    ds7 = analysis.bin_profiles(profiles + [_make_profile('apr', 0.5, 0.5, [40], timestamp='2020-04-01T00:00:00Z')],
                                levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1), time_bin='3MS')
    assert ds7.sizes['time'] == 2 and numpy.array_equal(ds7['n_profiles'].data[:, 0, 0], [4, 1])

    # calendar bins start at midnight regardless of the profiles' clock times
    odd_hours = [
        _make_profile('a', 0.5, 0.5, [1], timestamp='2020-01-15T06:30:00Z'),
        _make_profile('b', 0.5, 0.5, [3], timestamp='2020-02-01T00:00:00Z'),   # first instant of Feb -> Feb, not Jan
        _make_profile('c', 0.5, 0.5, [5], timestamp='2020-02-29T23:45:00Z'),
    ]
    ds8 = analysis.bin_profiles(odd_hours, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1), time_bin='MS')
    assert numpy.array_equal(ds8['time_bnds'].data[:, 0], numpy.array(['2020-01-01', '2020-02-01'], dtype='datetime64[ns]')), 'edges at midnight, not 06:30'
    assert numpy.array_equal(ds8['time_bnds'].data[:, 1], numpy.array(['2020-02-01', '2020-03-01'], dtype='datetime64[ns]'))
    assert numpy.array_equal(ds8['n_profiles'].data[:, 0, 0], [1, 2])
    ds9 = analysis.bin_profiles(odd_hours, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1), time_bin='W-MON')
    assert all(pandas.Timestamp(t).weekday() == 0 and pandas.Timestamp(t).time() == datetime.time(0) for t in ds9['time_bnds'].data.ravel()), 'weekly edges are Monday midnights'
    # ... and an explicit calendar range with a clock time is rejected
    with pytest.raises(ValueError, match='midnight'):
        analysis.bin_profiles(odd_hours, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                              time_bin='MS', time_range=('2020-01-01T06:30', '2020-03-01T06:30'))

    # a range not on the calendar boundary does not fit
    with pytest.raises(ValueError, match='do not fit'):
        analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                              time_bin='MS', time_range=('2020-01-15', '2020-04-01'))
    # ... nor does a whole-boundary range that isn't a whole number of bins
    with pytest.raises(ValueError, match='do not fit'):
        analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                              time_bin='3MS', time_range=('2020-01-01', '2020-05-01'))
    with pytest.raises(ValueError, match='do not fit'):
        analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                              time_bin='MS', time_range=('2020-01-01', '2020-04-15'))
    # calendar bins never overlap
    with pytest.raises(ValueError, match='time_step'):
        analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1), time_bin='MS', time_step='10D')


def test_bin_profiles_time_overlapping():
    # 20-day bins every 10 days over 40 days: 3 overlapping bins
    levels = [0]
    profiles = [
        _make_profile('a', 0.5, 0.5, [1], timestamp='2020-01-05T00:00:00Z'),   # day 4:  bin 0 only
        _make_profile('b', 0.5, 0.5, [3], timestamp='2020-01-16T00:00:00Z'),   # day 15: bins 0 and 1
        _make_profile('c', 0.5, 0.5, [5], timestamp='2020-01-26T00:00:00Z'),   # day 25: bins 1 and 2
        _make_profile('d', 0.5, 0.5, [7], timestamp='2020-02-10T00:00:00Z'),   # day 40: bin 2 only (closed on top)
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                               time_bin='20D', time_step='10D', time_range=('2020-01-01', '2020-02-10'))
    assert ds.sizes['time'] == 3
    assert numpy.array_equal(ds['time'].data, numpy.array(['2020-01-11', '2020-01-21', '2020-01-31'], dtype='datetime64[ns]')), 'centers spaced by time_step'
    assert numpy.array_equal(ds['n_profiles'].data[:, 0, 0], [2, 2, 2])
    assert numpy.allclose(ds['temperature'].data[:, 0, 0, 0], [2, 4, 6])
    assert ds['n_profiles'].data.sum() == 6 > len(profiles), 'with overlapping bins profiles are counted more than once'
    assert ds.attrs['time_step'] == '10 days 00:00:00'

    # explicit step equal to bin is the default
    ds_default = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                                       time_bin='20D', time_range=('2020-01-01', '2020-02-10'))
    ds_explicit = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                                        time_bin='20D', time_step='20D', time_range=('2020-01-01', '2020-02-10'))
    assert ds_default.identical(ds_explicit)

    # step larger than bin would leave gaps
    with pytest.raises(ValueError, match='cannot exceed time_bin'):
        analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                              time_bin='10D', time_step='20D', time_range=('2020-01-01', '2020-02-10'))
    # bins that don't fit the range
    with pytest.raises(ValueError, match='do not fit'):
        analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                              time_bin='7D', time_range=('2020-01-01', '2020-02-10'))
    with pytest.raises(ValueError, match='wider than'):
        analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1),
                              time_bin='60D', time_range=('2020-01-01', '2020-02-10'))


def test_bin_profiles_time_validation():
    levels = [0]
    stamped = [_make_profile('a', 0.5, 0.5, [1], timestamp='2020-01-05T00:00:00Z')]
    unstamped = [_make_profile('b', 0.5, 0.5, [1])]
    kw = dict(lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1))

    # time options require time_bin
    with pytest.raises(ValueError, match='time_step requires time_bin'):
        analysis.bin_profiles(stamped, levels, time_step='1D', **kw)
    with pytest.raises(ValueError, match='time_range requires time_bin'):
        analysis.bin_profiles(stamped, levels, time_range=('2020-01-01', '2020-02-01'), **kw)
    # every profile needs a timestamp once time binning is on, but not otherwise
    with pytest.raises(ValueError, match='no timestamp'):
        analysis.bin_profiles(stamped + unstamped, levels, time_bin='1D', **kw)
    assert analysis.bin_profiles(stamped + unstamped, levels, **kw)['n_profiles'].data.sum() == 2
    # nothing to infer a range from
    with pytest.raises(ValueError, match='time_range must be given'):
        analysis.bin_profiles([], levels, time_bin='1D', **kw)
    ds = analysis.bin_profiles([], levels, time_bin='MS', time_range=('2020-01-01', '2020-03-01'), **kw)
    assert ds.sizes['time'] == 2 and ds['n_profiles'].data.sum() == 0
    # garbage time_bin
    with pytest.raises(ValueError, match='neither a duration'):
        analysis.bin_profiles(stamped, levels, time_bin='fortnightly', **kw)
    # malformed ranges
    with pytest.raises(ValueError, match='start < end'):
        analysis.bin_profiles(stamped, levels, time_bin='1D', time_range=('2020-02-01', '2020-01-01'), **kw)
    with pytest.raises(ValueError, match='timezone-naive'):
        analysis.bin_profiles(stamped, levels, time_bin='1D', time_range=('2020-01-01T00:00:00Z', '2020-02-01'), **kw)
    with pytest.raises(ValueError, match='must be positive'):
        analysis.bin_profiles(stamped, levels, time_bin='0D', time_range=('2020-01-01', '2020-02-01'), **kw)

    # a single profile with no time_range still yields one bin containing it
    ds = analysis.bin_profiles(stamped, levels, time_bin='MS', **kw)
    assert ds.sizes['time'] == 1 and ds['n_profiles'].data.sum() == 1
    ds = analysis.bin_profiles(stamped, levels, time_bin='10D', **kw)
    assert ds.sizes['time'] == 1 and ds['n_profiles'].data.sum() == 1


def test_bin_profiles_time_and_space_together():
    # time bins are independent of spatial bins: a 2x1 spatial grid over 2 months
    levels = [0, 5]
    profiles = [
        _make_profile('s_jan', 0.5, 2, [1, 1], timestamp='2020-01-10T00:00:00Z'),   # south, Jan
        _make_profile('n_jan', 0.5, 7, [2, 2], timestamp='2020-01-20T00:00:00Z'),   # north, Jan
        _make_profile('n_feb_a', 0.5, 8, [4, 4], timestamp='2020-02-05T00:00:00Z'), # north, Feb
        _make_profile('n_feb_b', 0.5, 9, [6, 6], timestamp='2020-02-25T00:00:00Z'), # north, Feb
        # south, Feb is empty
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=5, lon_bin=1, lat_range=(0, 10), lon_range=(0, 1), time_bin='MS')
    assert ds['temperature'].shape == (2, 2, 1, 2), '(time, latitude, longitude, level)'
    assert numpy.array_equal(ds['n_profiles'].data[:, :, 0], [[1, 1], [0, 2]])
    assert numpy.allclose(ds['temperature'].sel(time='2020-01-16T12', latitude=2.5, longitude=0.5).data, [1, 1])
    assert numpy.allclose(ds['temperature'].sel(time='2020-01-16T12', latitude=7.5, longitude=0.5).data, [2, 2])
    assert numpy.allclose(ds['temperature'].sel(time='2020-02-15T12', latitude=7.5, longitude=0.5).data, [5, 5])
    assert numpy.all(numpy.isnan(ds['temperature'].sel(time='2020-02-15T12', latitude=2.5, longitude=0.5).data))
    # a profile only ever influences its own time bin
    assert ds['temperature'].isel(time=0).sum() == 3 * 2 and ds['temperature'].isel(time=1).sum() == 5 * 2
    # the dataset round-trips through netCDF (attrs are all scalars/strings)
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        ds.to_netcdf(os.path.join(d, 'x.nc'))
        back = xarray.open_dataset(os.path.join(d, 'x.nc'))
        assert back.sizes['time'] == 2 and 'time_bnds' in back
        back.close()


def test_bin_profiles_n_obs():
    # n_obs counts non-NaN values level by level; n_profiles counts profiles per cell
    levels = [0, 10, 20]
    profiles = [
        _make_profile('a', 0.5, 0.5, [1, 2, numpy.nan]),
        _make_profile('b', 0.5, 0.5, [3, numpy.nan, numpy.nan]),
        _make_profile('c', 0.5, 0.5, [5, 6, 7]),
    ]
    ds = analysis.bin_profiles(profiles, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 2))
    assert ds['n_obs'].dims == ('latitude', 'longitude', 'level')
    assert numpy.array_equal(ds['n_obs'].data[0, 0], [3, 2, 1]), 'per-level counts of values that entered the mean'
    assert numpy.array_equal(ds['n_obs'].data[0, 1], [0, 0, 0]), 'empty cell'
    assert ds['n_profiles'].data[0, 0] == 3
    assert numpy.allclose(ds['temperature'].data[0, 0], [3, 4, 7]), 'nanmean over the available values'
    assert numpy.all(ds['n_obs'].data <= ds['n_profiles'].data[..., None]), 'n_obs never exceeds n_profiles'

    # with time binning the same, with a leading time dim
    stamped = [_make_profile(p.id, 0.5, 0.5, [1, numpy.nan, 3], timestamp=f'2020-0{k+1}-10T00:00:00Z') for k, p in enumerate(profiles)]
    ds = analysis.bin_profiles(stamped, levels, lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1), time_bin='MS')
    assert ds['n_obs'].dims == ('time', 'latitude', 'longitude', 'level')
    assert numpy.array_equal(ds['n_obs'].data[:, 0, 0, :], [[1, 0, 1]] * 3)


# ---------------------------------------------------------------------------
# analysis.climatology
# ---------------------------------------------------------------------------

def _stamped(pid, values, when, lon=0.5, lat=0.5):
    return _make_profile(pid, lon, lat, values, timestamp=when)


def test_climatology_matches_pooling():
    # Weighted by n_obs, the climatology of monthly bins must equal binning all the
    # profiles of each calendar month together directly. Uneven sampling across years
    # and level-wise NaNs are both present so that weighted and unweighted differ.
    levels = [0, 100]
    profiles = [
        _stamped('j19',  [10, 10],         '2019-01-10T00:00:00Z'),
        _stamped('j20a', [1, numpy.nan],   '2020-01-05T00:00:00Z'),
        _stamped('j20b', [2, 2],           '2020-01-15T00:00:00Z'),
        _stamped('j20c', [3, 3],           '2020-01-25T00:00:00Z'),
        _stamped('f19',  [5, 5],           '2019-02-10T00:00:00Z'),
        _stamped('f21',  [7, numpy.nan],   '2021-02-20T00:00:00Z'),
    ]
    kw = dict(lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1))
    monthly = analysis.bin_profiles(profiles, levels, time_bin='MS', time_range=('2019-01-01', '2022-01-01'), **kw)
    clim = analysis.climatology(monthly, by='month')

    assert clim['temperature'].dims == ('month', 'latitude', 'longitude', 'level')
    assert numpy.array_equal(clim['month'].data, numpy.arange(1, 13)), 'all 12 months present even when unsampled'

    # pooled reference: every January profile in one bin, every February profile in one bin
    jan = analysis.bin_profiles([p for p in profiles if p.timestamp.month == 1], levels, **kw)
    feb = analysis.bin_profiles([p for p in profiles if p.timestamp.month == 2], levels, **kw)
    assert numpy.allclose(clim['temperature'].sel(month=1).data, jan['temperature'].data), 'January climatology == pooled January bin'
    assert numpy.allclose(clim['temperature'].sel(month=2).data, feb['temperature'].data), 'February climatology == pooled February bin'
    assert numpy.allclose(clim['temperature'].sel(month=1).data[0, 0], [16 / 4, 15 / 3]), 'level 100 has only 3 values in January'
    assert numpy.all(numpy.isnan(clim['temperature'].sel(month=slice(3, 12)).data)), 'unsampled months are NaN'

    assert numpy.array_equal(clim['n_obs'].sel(month=1).data[0, 0], [4, 3])
    assert numpy.array_equal(clim['n_profiles'].data[:, 0, 0], [4, 2] + [0] * 10)
    assert numpy.array_equal(clim['n_bins'].data[:, 0, 0], [2, 2] + [0] * 10), 'two Januaries and two Februaries contributed'
    assert clim.attrs['climatology_by'] == 'month' and clim.attrs['climatology_weighted'] == 1
    assert clim.attrs['time_bin'] == 'MS', 'source attrs carried through'

    # unweighted: every year counts equally -> mean of the two January bin means
    flat = analysis.climatology(monthly, by='month', weighted=False)
    assert numpy.isclose(flat['temperature'].sel(month=1).data[0, 0, 0], (10 + 2) / 2)
    assert numpy.allclose(flat['temperature'].sel(month=1).data, monthly['temperature'].groupby('time.month').mean('time').sel(month=1).data)
    assert flat.attrs['climatology_weighted'] == 0
    assert numpy.array_equal(flat['n_obs'].data, clim['n_obs'].data), 'counts are reported the same way either way'


def test_climatology_seasons_and_other_groupings():
    levels = [0]
    profiles = [
        _stamped('dec', [1], '2019-12-15T00:00:00Z'), _stamped('jan', [3], '2020-01-15T00:00:00Z'),
        _stamped('apr', [10], '2020-04-15T00:00:00Z'), _stamped('jul', [20], '2020-07-15T00:00:00Z'),
        _stamped('oct_a', [30], '2020-10-15T00:00:00Z'), _stamped('oct_b', [50], '2021-10-15T00:00:00Z'),
    ]
    kw = dict(lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1))
    monthly = analysis.bin_profiles(profiles, levels, time_bin='MS', **kw)

    s = analysis.climatology(monthly, by='season')
    assert list(s['season'].data) == ['DJF', 'MAM', 'JJA', 'SON'], 'seasons in calendar order, not alphabetical'
    assert numpy.allclose(s['temperature'].data[:, 0, 0, 0], [2, 10, 20, 40])
    assert numpy.array_equal(s['n_bins'].data[:, 0, 0], [2, 1, 1, 2])

    # seasonal bins straight from bin_profiles give the same seasonal climatology
    seasonal = analysis.bin_profiles(profiles, levels, time_bin='QS-DEC', **kw)
    s2 = analysis.climatology(seasonal, by='season')
    assert numpy.allclose(s2['temperature'].data, s['temperature'].data)

    # daily bins nest inside every grouping
    daily = analysis.bin_profiles(profiles, levels, time_bin='D', **kw)
    d = analysis.climatology(daily, by='dayofyear')
    assert d.sizes['dayofyear'] == 366 and d['n_profiles'].data.sum() == len(profiles)
    # dayofyear shifts by one after Feb 29 in leap years: Oct 15 is day 289 in 2020 but 288 in 2021
    assert numpy.isclose(d['temperature'].sel(dayofyear=289).data[0, 0, 0], 30) and numpy.isclose(d['temperature'].sel(dayofyear=288).data[0, 0, 0], 50)
    w = analysis.climatology(daily, by='week')
    assert w.sizes['week'] == 53 and w['n_profiles'].data.sum() == len(profiles)
    assert numpy.allclose(analysis.climatology(daily, by='month')['temperature'].data, analysis.climatology(monthly, by='month')['temperature'].data, equal_nan=True), 'daily bins rolled up to months match monthly bins'

    # the result round-trips through netCDF
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmp:
        s.to_netcdf(os.path.join(tmp, 'clim.nc'))
        back = xarray.open_dataset(os.path.join(tmp, 'clim.nc'))
        assert list(back['season'].data) == ['DJF', 'MAM', 'JJA', 'SON']
        back.close()


def test_climatology_rejects_misaligned_bins():
    levels = [0]
    kw = dict(lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1))
    profiles = [_stamped('a', [1], '2020-01-15T00:00:00Z'), _stamped('b', [3], '2020-06-15T00:00:00Z')]

    # fixed 30-day bins straddle month boundaries
    thirty = analysis.bin_profiles(profiles, levels, time_bin='30D', time_range=('2020-01-01', '2020-06-29'), **kw)
    with pytest.raises(ValueError, match='straddles month'):
        analysis.climatology(thirty, by='month')
    # monthly bins are coarser than weeks or days
    monthly = analysis.bin_profiles(profiles, levels, time_bin='MS', **kw)
    with pytest.raises(ValueError, match='straddles week'):
        analysis.climatology(monthly, by='week')
    with pytest.raises(ValueError, match='straddles dayofyear'):
        analysis.climatology(monthly, by='dayofyear')
    # calendar quarters starting in January straddle the DJF/MAM seasons; QS-DEC does not
    with pytest.raises(ValueError, match='straddles season'):
        analysis.climatology(analysis.bin_profiles(profiles, levels, time_bin='QS', **kw), by='season')
    analysis.climatology(analysis.bin_profiles(profiles, levels, time_bin='QS-DEC', **kw), by='season')
    # a year is coarser than everything
    with pytest.raises(ValueError, match='straddles month'):
        analysis.climatology(analysis.bin_profiles(profiles, levels, time_bin='YS', **kw), by='month')
    # overlapping bins would count profiles more than once
    overlapping = analysis.bin_profiles(profiles, levels, time_bin='2D', time_step='1D', time_range=('2020-01-01', '2020-07-01'), **kw)
    with pytest.raises(ValueError, match='overlap'):
        analysis.climatology(overlapping, by='month')
    # fixed-width bins that happen to nest are fine (12h bins never straddle a day, hence never a month)
    analysis.climatology(analysis.bin_profiles(profiles, levels, time_bin='12h', time_range=('2020-01-01', '2020-07-01'), **kw), by='month')
    # ... while 2-day bins from Jan 1 eventually straddle a month boundary (Jan 31 - Feb 2)
    with pytest.raises(ValueError, match='straddles month'):
        analysis.climatology(analysis.bin_profiles(profiles, levels, time_bin='2D', time_range=('2020-01-01', '2020-07-01'), **kw), by='month')


def test_climatology_validation():
    levels = [0]
    kw = dict(lat_bin=1, lon_bin=1, lat_range=(0, 1), lon_range=(0, 1))
    profiles = [_stamped('a', [1], '2020-01-15T00:00:00Z')]
    monthly = analysis.bin_profiles(profiles, levels, time_bin='MS', **kw)
    no_time = analysis.bin_profiles(profiles, levels, **kw)

    with pytest.raises(ValueError, match="no 'time'"):
        analysis.climatology(no_time)
    with pytest.raises(ValueError, match='not supported'):
        analysis.climatology(monthly, by='fortnight')
    with pytest.raises(ValueError, match="no variable 'salinity'"):
        analysis.climatology(monthly, varname='salinity')
    # varname inference: ambiguous when two data variables are present, explicit works
    two = monthly.assign(salinity=monthly['temperature'] * 2)
    with pytest.raises(ValueError, match='could not infer varname'):
        analysis.climatology(two)
    assert numpy.allclose(analysis.climatology(two, varname='salinity')['salinity'].sel(month=1).data, 2)


# ---------------------------------------------------------------------------
# analysis.remove_seasonal_and_trend
# ---------------------------------------------------------------------------

def _monthly_times(start='2000-01-01', n=120):
    return pandas.date_range(start, periods=n, freq='MS')


def _years(times):
    # elapsed time in 365.25-day years from the first sample; the helper's harmonics use the same year length
    return numpy.asarray((times - times[0]) / pandas.Timedelta(days=365.25), dtype=float)


def _harmonics(t, amps=((2.0, 1.0), (0.5, -0.25))):
    # amps[k-1] = (cos amplitude, sin amplitude) of harmonic k
    out = numpy.zeros_like(t)
    for k, (a, b) in enumerate(amps, start=1):
        out += a * numpy.cos(2 * numpy.pi * k * t) + b * numpy.sin(2 * numpy.pi * k * t)
    return out


def _series(values, times, name='x'):
    return xarray.DataArray(values, dims=['timestamp'], coords={'timestamp': times}, name=name)


def test_rsat_climatology_matches_monthly_means():
    rng = numpy.random.default_rng(0)
    times = _monthly_times(n=120)
    da = _series(rng.normal(size=120), times)

    anom = analysis.remove_seasonal_and_trend(da, seasonal='climatology', trend=None)
    expected = da.groupby('timestamp.month') - da.groupby('timestamp.month').mean()
    assert numpy.allclose(anom.data, expected.data), 'climatology with no trend is exactly removal of the monthly means'
    assert anom.dims == da.dims and anom['timestamp'].equals(da['timestamp']), 'output keeps the input dims and coordinate'

    comps = analysis.remove_seasonal_and_trend(da, seasonal='climatology', trend=None, return_components=True)
    assert isinstance(comps, xarray.Dataset) and set(comps.data_vars) == {'anomaly', 'climatology', 'trend'}
    monthly = da.groupby('timestamp.month').mean()
    assert numpy.allclose(comps['climatology'].data, monthly.sel(month=times.month).data), 'climatology component is the monthly mean at each time'
    assert numpy.allclose(comps['trend'].data, 0), 'no trend requested -> trend component is identically zero'
    assert numpy.allclose(comps['anomaly'].data, anom.data), 'anomaly component matches the plain return'


def test_rsat_mean_only():
    rng = numpy.random.default_rng(1)
    times = _monthly_times(n=60)
    da = _series(rng.normal(size=60) + 7, times)

    comps = analysis.remove_seasonal_and_trend(da, seasonal=None, trend=None, return_components=True)
    assert numpy.allclose(comps['climatology'].data, da.mean().item()), 'seasonal=None removes only the time mean'
    assert numpy.allclose(comps['anomaly'].data, da.data - da.mean().item())
    assert numpy.allclose(comps['trend'].data, 0)


def test_rsat_harmonic_recovery():
    times = _monthly_times(n=120)
    t = _years(times)
    da = _series(10 + _harmonics(t), times)

    anom = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', n_harmonics=2, trend=None)
    assert numpy.allclose(anom.data, 0, atol=1e-8), 'annual + semiannual harmonics are recovered exactly'

    # one harmonic only leaves the semiannual signal behind
    anom1 = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', n_harmonics=1, trend=None)
    # (uneven month lengths make the two harmonics very slightly non-orthogonal on a monthly grid, hence the tolerance)
    assert numpy.allclose(anom1.data, _harmonics(t, amps=((0, 0), (0.5, -0.25))), atol=0.01), 'the unmodelled semiannual harmonic is what remains'

    # extra harmonics are harmless on a signal that doesn't contain them
    anom3 = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', n_harmonics=3, trend=None)
    assert numpy.allclose(anom3.data, 0, atol=1e-8)

    # the harmonic fit doesn't need regular sampling
    rng = numpy.random.default_rng(2)
    irregular = pandas.DatetimeIndex(sorted(pandas.Timestamp('2000-01-01') + pandas.to_timedelta(rng.integers(0, 365 * 8, size=150), unit='D')))
    ti = _years(irregular)
    da_irr = _series(3 + _harmonics(ti), irregular)
    anom_irr = analysis.remove_seasonal_and_trend(da_irr, seasonal='harmonic', n_harmonics=2, trend=None)
    assert numpy.allclose(anom_irr.data, 0, atol=1e-8), 'harmonics fit irregularly sampled records'


def test_rsat_linear_trend_joint_fit():
    # 30 months, Jan..Jun: a record that doesn't cover whole years, where fitting the
    # climatology first and then the trend would bias both. The joint fit is exact.
    times = _monthly_times(n=30)
    t = _years(times)
    monthly_cycle = numpy.array([3, 2, 1, 0, -1, -2, -3, -2, -1, 0, 1, 2], dtype=float)[times.month - 1]
    da = _series(5 + 0.3 * t + monthly_cycle, times)

    comps = analysis.remove_seasonal_and_trend(da, seasonal='climatology', trend='linear', return_components=True)
    assert numpy.allclose(comps['anomaly'].data, 0, atol=1e-8), 'climatology + linear trend recovered jointly'
    trend = comps['trend'].data
    assert numpy.allclose(numpy.diff(trend) / numpy.diff(t), 0.3), 'trend component has the right slope in units per year'
    # the trend is anchored at zero at the midpoint of the fit period, so the climatology carries the level there
    t_mid = (times.min() + (times.max() - times.min()) / 2)
    i_before, i_after = numpy.searchsorted(times, t_mid) - 1, numpy.searchsorted(times, t_mid)
    assert trend[i_before] <= 0 <= trend[i_after], 'trend crosses zero at the centre of the fit period'
    clim = comps['climatology'].data
    assert numpy.allclose(clim[times.month == 1], clim[times.month == 1][0]), 'climatology is one value per calendar month'

    # same signal, harmonic seasonal model: the step-like monthly cycle is not a pure 2-harmonic signal, so
    # the anomaly is not zero, but the trend slope is still recovered to good accuracy
    comps_h = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', n_harmonics=2, trend='linear', return_components=True)
    slope = numpy.polyfit(t, comps_h['trend'].data, 1)[0]
    assert abs(slope - 0.3) < 0.05

    # a record that is a whole number of years: sequential and joint estimates coincide
    times = _monthly_times(n=120)
    t = _years(times)
    da = _series(5 + 0.3 * t + numpy.array([3, 2, 1, 0, -1, -2, -3, -2, -1, 0, 1, 2], dtype=float)[times.month - 1], times)
    comps = analysis.remove_seasonal_and_trend(da, seasonal='climatology', trend='linear', return_components=True)
    assert numpy.allclose(comps['anomaly'].data, 0, atol=1e-8)
    assert numpy.allclose(numpy.polyfit(t, comps['trend'].data, 1)[0], 0.3)


def test_rsat_quadratic_trend():
    times = _monthly_times(n=240)
    t = _years(times)
    da = _series(1 + 0.1 * t + 0.05 * t ** 2 + _harmonics(t), times)

    comps = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', n_harmonics=2, trend='quadratic', return_components=True)
    assert numpy.allclose(comps['anomaly'].data, 0, atol=1e-7), 'quadratic baseline + harmonics recovered'
    # the trend component is a quadratic in time with the right curvature (the linear/constant parts
    # depend on where the fit is centred, the curvature does not)
    assert numpy.isclose(numpy.polyfit(t, comps['trend'].data, 2)[0], 0.05)
    assert numpy.allclose(comps['anomaly'].data + comps['climatology'].data + comps['trend'].data, da.data), 'components sum to the input'

    # a linear trend can't absorb the curvature
    anom_lin = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', n_harmonics=2, trend='linear')
    assert numpy.abs(anom_lin.data).max() > 1, 'residual curvature is left in the anomaly'
    assert numpy.isclose(numpy.polyfit(t, anom_lin.data, 2)[0], 0.05, atol=1e-6), 'and it is exactly the unmodelled quadratic term'

    # climatology + quadratic also works
    da_c = _series(1 + 0.1 * t + 0.05 * t ** 2 + numpy.arange(12, dtype=float)[times.month - 1], times)
    anom_c = analysis.remove_seasonal_and_trend(da_c, seasonal='climatology', trend='quadratic')
    assert numpy.allclose(anom_c.data, 0, atol=1e-7)


def test_rsat_fit_period():
    times = _monthly_times(n=240)  # 2000-2019
    t = _years(times)
    base = 2 + 0.1 * t + _harmonics(t)
    # a 1-unit shift after 2010 that must survive as anomaly when the model is fit to 2000-2009 only
    shift = numpy.where(times >= pandas.Timestamp('2010-01-01'), 1.0, 0.0)
    da = _series(base + shift, times)

    anom = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', n_harmonics=2, trend='linear',
                                              fit_period=('2000-01-01', '2009-12-31'))
    first, second = times < pandas.Timestamp('2010-01-01'), times >= pandas.Timestamp('2010-01-01')
    assert numpy.allclose(anom.data[first], 0, atol=1e-8), 'anomaly is zero inside the fit period'
    assert numpy.allclose(anom.data[second], 1, atol=1e-8), 'the fitted model is extrapolated over the whole record'

    # fitting on the full record instead smears the shift into the trend and the anomaly
    anom_full = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', n_harmonics=2, trend='linear')
    assert not numpy.allclose(anom_full.data[second], 1, atol=0.1)

    # fit_period bounds are inclusive on both ends
    anom_a = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', fit_period=('2000-01-01', '2009-12-01'))
    anom_b = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', fit_period=('2000-01-01', '2009-12-31'))
    assert numpy.allclose(anom_a.data, anom_b.data), 'a timestamp exactly on the end bound is included'
    anom_c = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', fit_period=('2000-01-01', '2009-11-30'))
    assert not numpy.allclose(anom_a.data, anom_c.data), 'dropping 2009-12-01 changes the fit'

    with pytest.raises(ValueError, match='no time steps inside fit_period'):
        analysis.remove_seasonal_and_trend(da, fit_period=('1990-01-01', '1990-12-31'))

    # an unsampled calendar month in the fit period can't be given a climatology: those times come back NaN
    daily = pandas.date_range('2000-01-01', '2001-12-31', freq='D')
    td = _years(daily)
    da_d = _series(numpy.arange(12, dtype=float)[daily.month - 1] + 0.2 * td, daily)
    anom_d = analysis.remove_seasonal_and_trend(da_d, seasonal='climatology', trend='linear',
                                                fit_period=('2000-01-01', '2000-06-30'))
    in_months = daily.month <= 6
    assert numpy.allclose(anom_d.data[in_months], 0, atol=1e-8), 'Jan-Jun are fit from the first half of 2000 and extrapolated to 2001'
    assert numpy.all(numpy.isnan(anom_d.data[~in_months])), 'Jul-Dec never appear in the fit period -> NaN'
    # daily data get a step-function monthly climatology
    comps_d = analysis.remove_seasonal_and_trend(da_d, seasonal='climatology', trend=None, return_components=True)
    jan = comps_d['climatology'].data[daily.month == 1]
    assert numpy.allclose(jan, jan[0]), 'one climatology value per calendar month even with daily sampling'


def test_rsat_nan_handling():
    times = _monthly_times(n=120)
    t = _years(times)
    signal = 4 + 0.2 * t + _harmonics(t)
    field = numpy.tile(signal, (4, 1))  # (latitude, timestamp)
    gaps = [5, 6, 40, 77]
    field[1, gaps] = numpy.nan                 # a few gaps
    field[2, :] = numpy.nan                    # nothing at all
    field[3, 4:] = numpy.nan                   # 4 samples: fewer than the 6 model parameters
    da = xarray.DataArray(field, dims=['latitude', 'timestamp'], coords={'latitude': [0, 1, 2, 3], 'timestamp': times})

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        comps = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', n_harmonics=2, trend='linear', return_components=True)

    assert comps['anomaly'].dims == ('latitude', 'timestamp'), 'dims order is preserved'
    a = comps['anomaly'].data
    assert numpy.allclose(a[0], 0, atol=1e-8), 'complete series'
    ok = numpy.ones(120, dtype=bool); ok[gaps] = False
    assert numpy.allclose(a[1, ok], 0, atol=1e-8), 'gappy series is fit on its valid samples'
    assert numpy.all(numpy.isnan(a[1, gaps])), 'anomaly is NaN where the input is NaN'
    assert numpy.allclose(comps['climatology'].data[1], comps['climatology'].data[0], atol=1e-8), 'gapped and complete fits agree on an exact signal'
    assert numpy.allclose(comps['trend'].data[1], comps['trend'].data[0], atol=1e-8)
    assert numpy.all(numpy.isnan(a[2])) and numpy.all(numpy.isnan(comps['climatology'].data[2])), 'all-NaN series stays NaN'
    assert numpy.all(numpy.isnan(a[3])), 'too few samples to fit -> NaN rather than a garbage fit'

    # gaps that fall outside the fit period don't demote a series to the per-point path, and the result is the same
    field2 = numpy.tile(signal, (2, 1))
    field2[1, 100:105] = numpy.nan
    da2 = xarray.DataArray(field2, dims=['latitude', 'timestamp'], coords={'latitude': [0, 1], 'timestamp': times})
    comps2 = analysis.remove_seasonal_and_trend(da2, seasonal='harmonic', trend='linear', fit_period=('2000-01-01', '2004-12-31'), return_components=True)
    assert numpy.allclose(comps2['climatology'].data[0], comps2['climatology'].data[1])
    assert numpy.all(numpy.isnan(comps2['anomaly'].data[1, 100:105])) and numpy.allclose(comps2['anomaly'].data[1, 105:], 0, atol=1e-8)

    # climatology mode on a gappy series equals per-month means of the available samples
    rng = numpy.random.default_rng(3)
    y = rng.normal(size=120); y[[3, 15, 27]] = numpy.nan
    da3 = _series(y, times)
    anom3 = analysis.remove_seasonal_and_trend(da3, seasonal='climatology')
    expected = da3.groupby('timestamp.month') - da3.groupby('timestamp.month').mean()
    assert numpy.allclose(anom3.data, expected.data, equal_nan=True)


def test_rsat_field_layout_and_smoothing():
    times = _monthly_times(n=48)
    t = _years(times)
    rng = numpy.random.default_rng(4)
    noise = rng.normal(size=(48, 2, 3))
    field = (1 + _harmonics(t))[:, None, None] + noise
    da = xarray.DataArray(field, dims=['timestamp', 'latitude', 'longitude'],
                          coords={'timestamp': times, 'latitude': [10, 20], 'longitude': [100, 110, 120]})

    # time-first layout: every grid point is fit separately and comes back in place
    comps = analysis.remove_seasonal_and_trend(da, seasonal='harmonic', n_harmonics=2, return_components=True)
    assert comps['anomaly'].dims == da.dims and comps['climatology'].dims == da.dims
    for j in range(2):
        for i in range(3):
            single = analysis.remove_seasonal_and_trend(da.isel(latitude=j, longitude=i), seasonal='harmonic', n_harmonics=2)
            assert numpy.allclose(comps['anomaly'].data[:, j, i], single.data), 'field fit equals per-series fit'
    assert not numpy.allclose(comps['climatology'].data[:, 0, 0], comps['climatology'].data[:, 1, 2]), 'noise makes each grid point its own fit'

    # a custom time dimension name
    da_t = da.rename({'timestamp': 'time'})
    anom_t = analysis.remove_seasonal_and_trend(da_t, time_dim='time', seasonal='harmonic', n_harmonics=2)
    assert numpy.allclose(anom_t.data, comps['anomaly'].data)

    # integer input is promoted to float
    da_int = xarray.DataArray(numpy.arange(48), dims=['timestamp'], coords={'timestamp': times})
    assert analysis.remove_seasonal_and_trend(da_int, seasonal=None, trend='linear').dtype.kind == 'f'

    # smoothing is a centred rolling mean of the anomaly, with NaN at the ends
    s = da.isel(latitude=0, longitude=0)
    raw = analysis.remove_seasonal_and_trend(s, seasonal='harmonic', n_harmonics=2)
    smooth = analysis.remove_seasonal_and_trend(s, seasonal='harmonic', n_harmonics=2, smooth_window=5)
    expected = raw.rolling(timestamp=5, center=True).mean()
    assert numpy.allclose(smooth.data, expected.data, equal_nan=True)
    assert numpy.all(numpy.isnan(smooth.data[:2])) and numpy.all(numpy.isnan(smooth.data[-2:])), 'window edges are NaN'
    assert numpy.allclose(smooth.data[2:-2], numpy.convolve(raw.data, numpy.ones(5) / 5, mode='valid'))
    assert smooth.dims == s.dims


def test_rsat_validation():
    times = _monthly_times(n=24)
    da = _series(numpy.arange(24, dtype=float), times)
    with pytest.raises(ValueError, match="seasonal must be"):
        analysis.remove_seasonal_and_trend(da, seasonal='monthly')
    with pytest.raises(ValueError, match="trend must be"):
        analysis.remove_seasonal_and_trend(da, trend='cubic')

    # the sample count must exceed the number of fitted parameters; otherwise the result is silently NaN
    short = _series(numpy.arange(12, dtype=float), _monthly_times(n=12))
    assert numpy.all(numpy.isnan(analysis.remove_seasonal_and_trend(short, seasonal='climatology').data)), '12 samples, 12 monthly means: not enough'
    thirteen = _series(numpy.arange(13, dtype=float), _monthly_times(n=13))
    assert numpy.isfinite(analysis.remove_seasonal_and_trend(thirteen, seasonal='climatology').data).all(), '13 samples, 12 parameters: fits'
    assert numpy.all(numpy.isnan(analysis.remove_seasonal_and_trend(thirteen, seasonal='climatology', trend='linear').data)), '13 samples, 13 parameters: not enough'
